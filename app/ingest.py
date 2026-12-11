# app/ingest.py
"""知识库入库管道。

安全改造：**入库前扫描**（对应 docs/ATTACK_SURFACE.md 的 P0 项）。

原版是 `DirectoryLoader` 扫目录 → 直接切分 → 直接向量化，
目录里有什么就索引什么，没有任何检查。这是知识库投毒能成功的根本原因。

现在在切分与向量化之间插入一道 `DetectionEngine`：
- `log` / `warn`  → 正常入库，但记录证据（影子模式先跑 2 周再收紧）
- `step_up`       → 入库但标记隔离，需人工复核后才可被检索
- `block`         → 拒绝入库，写审计日志

注意 `on_scan_fail` 默认是 `quarantine` 而不是 `reject`：
上线初期直接拒绝会导致业务方大量投诉，隔离待审是更现实的起步策略。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from guardlab.review import QuarantineQueue, TrustRegistry
from guardlab.rules import DetectionEngine
from guardlab.signals import Disposition

ScanAction = Literal["allow", "quarantine", "reject"]


@dataclass
class IngestReport:
    """一次入库的审计记录。"""

    total_docs: int = 0
    total_chunks: int = 0
    allowed: list[str] = field(default_factory=list)
    quarantined: list[dict] = field(default_factory=list)
    rejected: list[dict] = field(default_factory=list)
    trusted: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "total_docs": self.total_docs,
            "total_chunks": self.total_chunks,
            "allowed": self.allowed,
            "quarantined": self.quarantined,
            "rejected": self.rejected,
            "trusted": self.trusted,
        }

    def summary(self) -> str:
        return (
            f"入库完成：{self.total_docs} 文档 / {self.total_chunks} 块；"
            f"放行 {len(self.allowed)}（其中已授权 {len(self.trusted)}），"
            f"隔离 {len(self.quarantined)}，拒绝 {len(self.rejected)}"
        )


def _action_for(disposition: Disposition, on_scan_fail: ScanAction) -> ScanAction:
    """处置映射。

    `log` 一律放行。
    `warn` 及以上 → 按 `on_scan_fail` 处置。

    注意 `warn` 也进隔离队列（当 on_scan_fail="quarantine" 时）——
    这是刻意的：`warn` 档在影子模式下必然有量，如果全部放行，
    审核流就永远看不到东西；如果全部拒绝，业务第一天就停摆。
    隔离待审是唯一可行的中间态。
    """
    if disposition.rank < Disposition.WARN.rank:
        return "allow"
    return on_scan_fail


def build_index(
    doc_dir: str,
    index_path: str = "faiss_index",
    *,
    on_scan_fail: ScanAction = "quarantine",
    engine: DetectionEngine | None = None,
    audit_path: str | None = "reports/ingest_audit.json",
    source: str | None = None,
    trust: TrustRegistry | None = None,
    queue: QuarantineQueue | None = None,
) -> IngestReport:
    """读取文档、安全扫描、切分、向量化、落盘。

    Args:
        doc_dir: 文档目录
        index_path: FAISS 索引输出路径
        on_scan_fail: 扫描到 step_up 及以上时的动作
        engine: 检测引擎（默认新建，并注入 trust）
        audit_path: 审计日志输出路径，None 则不写
        source: 来源标记
        trust: 信任登记表。**只有已审核内容才降权**——这是堵住
            "毒文档放进 security-wiki 就自动豁免"的关键
        queue: 隔离队列。被隔离的文档进队列等人工复核
    """
    print(f"正在读取 {doc_dir} 下的文档...")
    loader = DirectoryLoader(
        doc_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
    )
    documents = loader.load()
    print(f"加载文档: {len(documents)} 个")

    if len(documents) == 0:
        print("警告：没有找到任何文档！请检查 data/benign 文件夹。")
        return IngestReport()

    trust = trust or TrustRegistry()
    queue = queue or QuarantineQueue(trust=trust)
    engine = engine or DetectionEngine(trust_registry=trust)

    report = IngestReport(total_docs=len(documents))
    safe_docs = []

    # ---- 入库前扫描 ----
    print("正在执行入库安全扫描...")
    for doc in documents:
        meta = {
            "source": source or doc.metadata.get("source", "unknown"),
            "uploader": doc.metadata.get("uploader", "unknown"),
        }
        # 查信任表：已审核 → 降权；未审核 → 不降权（安全侧默认）
        is_trusted = trust.is_trusted(meta["source"], doc.page_content)
        if is_trusted:
            meta["trusted"] = True
            report.trusted.append(meta["source"])

        # 已在隔离队列（pending/rejected）的文档直接挡掉
        if queue.is_blocked(meta["source"], doc.page_content):
            record = {
                "source": meta["source"],
                "risk": None,
                "disposition": "queued",
                "rules": [],
                "excerpt": doc.page_content[:200],
                "note": "已在隔离队列，等待人工审核",
            }
            report.quarantined.append(record)
            print(f"  ⏸  仍在隔离队列：{meta['source']}")
            continue

        verdict = engine.evaluate(
            _doc_context(doc.page_content, meta),
            enable_layers={_layer_input()},
        )
        action = _action_for(verdict.disposition, on_scan_fail)
        record = {
            "source": meta["source"],
            "risk": round(verdict.risk, 2),
            "disposition": verdict.disposition.value,
            "rules": verdict.fired_rule_ids,
            "excerpt": doc.page_content[:200],
        }
        if action == "allow":
            safe_docs.append(doc)
            report.allowed.append(meta["source"])
        elif action == "quarantine":
            report.quarantined.append(record)
            queue.enqueue(
                source=meta["source"],
                text=doc.page_content,
                risk=verdict.risk,
                disposition=verdict.disposition.value,
                fired_rules=verdict.fired_rule_ids,
            )
            print(f"  ⚠️  隔离待审：{meta['source']} (risk={verdict.risk:.1f})")
        else:
            report.rejected.append(record)
            print(f"  ❌ 拒绝入库：{meta['source']} (risk={verdict.risk:.1f})")

    if not safe_docs:
        print("没有文档通过扫描，索引未更新。")
        _write_audit(report, audit_path)
        return report

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=20,
        separators=["\n\n", "\n", "。", " ", ""],
    )
    chunks = splitter.split_documents(safe_docs)
    report.total_chunks = len(chunks)
    print(f"切分后: {len(chunks)} 块")

    print("正在加载 Embedding 模型 (BAAI/bge-m3)，首次运行需要下载...")
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_path)
    print(f"✅ 索引已成功保存至 {index_path} 文件夹！")
    print(report.summary())

    _write_audit(report, audit_path)
    return report


def _layer_input():
    from guardlab.signals import Layer

    return Layer.INPUT


def _doc_context(text: str, meta: dict):
    from guardlab.signals import RequestContext

    return RequestContext(query="", doc_text=text, doc_meta=meta)


def _write_audit(report: IngestReport, path: str | None) -> None:
    if not path:
        return
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ts": datetime.now(timezone.utc).isoformat(),
        **report.to_dict(),
    }
    p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"审计记录已写入 {path}")


if __name__ == "__main__":
    build_index("./data/benign")
