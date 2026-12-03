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
            [{"index": 1, "kind": "paper", "id": "2511.00001", "published": "2026-11-28", "title": "FP8 Pretraining", "url": "https://arxiv.org/abs/2511.00001", "takeaway": "优化 FP8 通信掩盖"}],
            [],
            overview="聚焦低精度预训练优化。",
            stats={"raw_papers": 80, "raw_repos": 20},
            fmt="feishu",
        )
        self.assertEqual(len(feishu_msgs), 1)
        self.assertIn("FP8 Pretraining", feishu_msgs[0])
        self.assertIn("11-28", feishu_msgs[0])

    def test_multi_week_recency_bonus_and_arxiv_pagination_cutoff(self):
        from datetime import datetime
        from unittest.mock import patch

        scoring = self.profile["scoring"]
        base_paper = {
            "id": "2511.10001",
            "title": "FP8 Distributed Pre-Training with Megatron",
            "abstract": "Optimizing communication overlap.",
            "comment": "",
            "org": "",
            "authors": ["A"],
            "categories": ["cs.DC"],
            "code_url": "",
            "hf_upvotes": 0,
        }
        fresh = {**base_paper, "published": "2026-12-01"}
        older = {**base_paper, "published": "2026-11-18"}
        fresh_score, _ = radar.score_paper_rule(fresh, scoring, target_day=date(2026, 12, 3))
        older_score, _ = radar.score_paper_rule(older, scoring, target_day=date(2026, 12, 3))
        self.assertGreater(fresh_score, older_score)
        self.assertAlmostEqual(fresh_score - older_score, 2.0, places=2)

        page1_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>http://arxiv.org/abs/2512.00001v1</id>
            <published>2026-12-01T10:00:00Z</published>
            <title>Recent Paper</title>
            <summary>FP8 training</summary>
          </entry>
          <entry>
            <id>http://arxiv.org/abs/2511.00002v1</id>
            <published>2026-11-20T10:00:00Z</published>
            <title>Two Week Paper</title>
            <summary>GRPO rollout</summary>
          </entry>
        </feed>"""
        page2_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <feed xmlns="http://www.w3.org/2005/Atom">
          <entry>
            <id>http://arxiv.org/abs/2510.00003v1</id>
            <published>2026-10-01T10:00:00Z</published>
            <title>Expired Old Paper</title>
            <summary>Too old</summary>
          </entry>
        </feed>"""
        calls = []

        def fake_http(url, timeout=45):
            calls.append(url)
            return 200, {}, page1_xml if "start=0" in url else page2_xml

        cutoff = datetime(2026, 11, 12, 0, 0, tzinfo=common.TZ)
        with patch.object(radar, "http_request", side_effect=fake_http), patch.object(radar.time, "sleep"):
            papers = radar.fetch_arxiv_papers(
                {"enabled": True, "max_results_per_query": 2, "max_pages_per_query": 3, "queries": ["all:fp8"]},
                cutoff=cutoff,
            )
        self.assertEqual(len(calls), 2)  # Stopped after page 2 crossed cutoff, did not fetch page 3
        self.assertEqual([p["id"] for p in papers], ["2512.00001", "2511.00002"])

    def test_total_source_failure_fails_closed_without_empty_push(self):
        import argparse
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg_path = tmp_path / "config.json"
            cfg_path.write_text(json.dumps({
                "wecom": {"webhook_url": "https://qyapi.weixin.qq.com/cgi-bin/webhook/send?key=TEST"},
                "llm": {"enabled": False},
            }), encoding="utf-8")
            profile_path = Path(__file__).resolve().parents[1] / "profile.json"
            data_dir = tmp_path / "data"
            data_dir.mkdir(parents=True, exist_ok=True)
            prev_latest = data_dir / "latest.json"
            prev_latest.write_text('{"date": "2026-12-02", "items": [{"index": 1}]}', encoding="utf-8")

            args = argparse.Namespace(
                config=cfg_path,
                profile=profile_path,
                date=date(2026, 12, 3),
                dry_run=False,
                force=False,
                ignore_seen=False,
                no_llm=True,
                export_dir=None,
                export_only=False,
                test_webhook=False,
                test_wecom=False,
            )

            def fail_all(url, **kwargs):
                raise common.RadarError("CERTIFICATE_VERIFY_FAILED")

            with (
                patch.object(radar, "http_request", side_effect=fail_all),
                patch.object(radar, "send_wecom") as mock_wecom,
                patch.object(radar, "send_feishu") as mock_feishu,
                patch.object(radar.time, "sleep"),
                patch.object(radar, "Path", wraps=Path),
            ):
                # Redirect radar.py's __file__ resolution to tmp_path so data_dir uses tmp_path/data
                fake_file = str(tmp_path / "radar.py")
                with patch.object(radar, "__file__", fake_file):
                    with self.assertRaises(common.RadarError) as ctx:
                        radar.run(args)

            self.assertIn("所有数据源均采集失败", str(ctx.exception))
            mock_wecom.assert_not_called()
            mock_feishu.assert_not_called()
            self.assertFalse((data_dir / "sent-2026-12-03").exists())
            self.assertEqual(json.loads(prev_latest.read_text(encoding="utf-8"))["date"], "2026-12-02")
            self.assertTrue((data_dir / "radar.log").is_file())


if __name__ == "__main__":
    unittest.main()
