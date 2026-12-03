#!/usr/bin/env python3
"""Offline unit tests for AI Infra Daily Radar & Paper Fetcher."""

import json
import tarfile
import io
import tempfile
import unittest
from datetime import date
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common
import radar
import fetch_paper


class TestAIInfraRadar(unittest.TestCase):
    def setUp(self):
        self.profile = json.loads(
            (Path(__file__).resolve().parents[1] / "profile.json").read_text(encoding="utf-8")
        )

    def test_canonical_arxiv_id_and_github_extraction(self):
        self.assertEqual(radar.canonical_arxiv_id("http://arxiv.org/abs/2511.12345v2"), "2511.12345")
        self.assertEqual(radar.canonical_arxiv_id("https://arxiv.org/pdf/2511.12345v1.pdf"), "2511.12345")
        self.assertEqual(
            radar.extract_github_url("Code available at https://github.com/deepseek-ai/DeepEP."),
            "https://github.com/deepseek-ai/DeepEP",
        )

    def test_rule_scoring_favors_ai_infra_and_rejects_unrelated(self):
        scoring = self.profile["scoring"]
        good_paper = {
            "id": "2511.00001",
            "title": "FlashRL: Asynchronous Off-Policy GRPO Post-Training with FP8 Rollout and Weight Sync",
            "abstract": "We optimize post-training RLVR with SGLang rollout and Megatron FSDP training overlap.",
            "comment": "Code at https://github.com/example/flashrl",
            "org": "NVIDIA",
            "authors": ["A. Researcher"],
            "categories": ["cs.DC", "cs.LG"],
            "code_url": "https://github.com/example/flashrl",
            "hf_upvotes": 42,
        }
        bad_paper = {
            "id": "2511.00002",
            "title": "A Comprehensive Survey on Medical Radiology MRI Segmentation",
            "abstract": "Clinical histopathology and CT scan analysis for healthcare.",
            "comment": "",
            "org": "",
            "authors": ["B. Doctor"],
            "categories": ["cs.CV"],
            "code_url": "",
            "hf_upvotes": 0,
        }
        good_score, good_hits = radar.score_paper_rule(good_paper, scoring)
        bad_score, _ = radar.score_paper_rule(bad_paper, scoring)
        self.assertGreater(good_score, 20.0)
        self.assertIn("fp8", [h.lower() for h in good_hits])
        self.assertLess(bad_score, 0.0)

    def test_render_radar_messages_respects_wecom_text_limit(self):
        papers = [
            {
                "index": i,
                "kind": "paper",
                "id": f"2511.0000{i}",
                "title": f"High-Throughput MoE Pre-Training System Optimization #{i}",
                "llm_score": 9.2,
                "tag": "预训练",
                "takeaway": "通过细粒度 All-to-All 通信与 GEMM 重叠将千卡 MFU 提升至 58%。",
                "url": f"https://arxiv.org/abs/2511.0000{i}",
                "code_url": f"https://github.com/example/moe-{i}",
                "hf_upvotes": 20,
                "org": "DeepSeek",
            }
            for i in range(1, 6)
        ]
        repos = [
            {
                "index": 6,
                "kind": "repo",
                "id": "example/fast-rl-engine",
                "title": "example/fast-rl-engine",
                "stars": 820,
                "tag": "后训练RL",
                "language": "CUDA",
                "takeaway": "训推分离架构，支持零拷贝 NCCL 权重同步。",
                "url": "https://github.com/example/fast-rl-engine",
            }
        ]
        msgs = radar.render_radar_messages(
            date(2026, 12, 1), papers, repos,
            overview="今日聚焦 MoE 通信掩盖与异步 RL 权重同步优化。",
            stats={"raw_papers": 120, "raw_repos": 40},
            fmt="wechat",
        )
        self.assertGreaterEqual(len(msgs), 1)
        for msg in msgs:
            self.assertLessEqual(len(msg.encode("utf-8")), 2048)
            self.assertNotIn("**", msg)
            self.assertNotIn("<font", msg)
        combined = "\n".join(msgs)
        self.assertIn("#1", combined)
        self.assertIn("#6", combined)

    def test_arxiv_html_parser_preserves_latex_math_and_tables_and_skips_bib(self):
        sample_html = """
        <html><body>
          <div class="ltx_page_navbar"><div>Navbar Link</div></div>
          <h1>Test Paper Title</h1>
          <h2>1 Introduction</h2>
          <p>We optimize loss <math alttext="\\mathcal{L} = \\sum_i x_i"><mi>L</mi><mo>=</mo></math> efficiently.</p>
          <table>
            <tr><th>System</th><th>MFU</th></tr>
            <tr><td>Baseline</td><td>42.1%</td></tr>
            <tr><td>Ours</td><td>56.8%</td></tr>
          </table>
          <section class="ltx_bibliography"><h2>References</h2><p>[1] Hidden citation</p></section>
        </body></html>
        """
        md, sections = fetch_paper.parse_arxiv_html(sample_html)
        self.assertNotIn("Navbar Link", md)
        self.assertIn("Test Paper Title", md)
        self.assertIn("$\\mathcal{L} = \\sum_i x_i$", md)
        self.assertIn("| Ours | 56.8% |", md)
        self.assertNotIn("Hidden citation", md)
        self.assertIn("1 Introduction", sections)

    def test_arxiv_latex_tar_extraction_expands_inputs(self):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            main_bytes = b"\\begin{document}\n\\section{Intro}\n% comment line\n\\input{method}\n\\bibliography{refs}\n\\end{document}"
            method_bytes = b"\\section{Method}\nFP8 All-to-All overlap."
            for name, data in [("main.tex", main_bytes), ("method.tex", method_bytes)]:
                info = tarfile.TarInfo(name=name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        md, sections = fetch_paper.extract_arxiv_latex_source(buf.getvalue())
        self.assertIn("FP8 All-to-All overlap.", md)
        self.assertNotIn("comment line", md)
        self.assertEqual(sections, ["Intro", "Method"])

    def test_resolve_target_from_latest_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            rp = Path(tmp) / "latest.json"
            rp.write_text(json.dumps({
                "date": "2026-12-01",
                "items": [
                    {"index": 1, "kind": "paper", "id": "2511.12345", "title": "Paper One", "url": "https://arxiv.org/abs/2511.12345"},
                    {"index": 6, "kind": "repo", "id": "volcengine/verl", "title": "volcengine/verl", "url": "https://github.com/volcengine/verl"},
                ],
            }), encoding="utf-8")
            self.assertEqual(fetch_paper.resolve_target("#1", rp)["id"], "2511.12345")
            self.assertEqual(fetch_paper.resolve_target("6", rp)["id"], "volcengine/verl")
            self.assertEqual(fetch_paper.resolve_target("https://github.com/NVIDIA/Megatron-LM", rp)["kind"], "repo")

    def test_seen_store_dedup_and_90_day_pruning(self):
        from datetime import timedelta

        with tempfile.TemporaryDirectory() as tmp:
            state_dir = Path(tmp)
            today = common.now_bj().date()
            recent = (today - timedelta(days=5)).isoformat()
            expired = (today - timedelta(days=120)).isoformat()
            radar.save_seen(
                state_dir,
                {
                    "paper:2511.00001": recent,
                    "repo:vllm-project/vllm@v0.8.0": recent,
                    "paper:2501.99999": expired,
                },
                keep_days=90,
            )
            loaded = radar.load_seen(state_dir)
            self.assertIn("paper:2511.00001", loaded)
            self.assertIn("repo:vllm-project/vllm@v0.8.0", loaded)
            self.assertNotIn("paper:2501.99999", loaded)

    def test_env_overrides_and_feishu_rendering(self):
        import os
        from unittest.mock import patch

        base_cfg = {"wecom": {"webhook_url": ""}, "feishu": {"webhook_url": ""}, "llm": {"enabled": True}, "github": {}}
        with patch.dict(os.environ, {"FEISHU_WEBHOOK_URL": "https://open.feishu.cn/mock", "GITHUB_TOKEN": "ghp_mock"}):
            merged = common.apply_env_overrides(base_cfg)
        self.assertEqual(merged["feishu"]["webhook_url"], "https://open.feishu.cn/mock")
        self.assertEqual(merged["github"]["token"], "ghp_mock")
        # Original dict must remain untouched
        self.assertEqual(base_cfg["feishu"]["webhook_url"], "")

        feishu_msgs = radar.render_radar_messages(
            date(2026, 12, 1),
            [{"index": 1, "kind": "paper", "id": "2511.00001", "title": "FP8 Pretraining", "url": "https://arxiv.org/abs/2511.00001", "takeaway": "优化 FP8 通信掩盖"}],
            [],
            overview="聚焦低精度预训练优化。",
            stats={"raw_papers": 80, "raw_repos": 20},
            fmt="feishu",
        )
        self.assertEqual(len(feishu_msgs), 1)
        self.assertIn("FP8 Pretraining", feishu_msgs[0])


if __name__ == "__main__":
    unittest.main()
