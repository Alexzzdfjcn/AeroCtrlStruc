"""Unit tests for check_glossary_coverage.py (zero external solver calls)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import check_glossary_coverage as checker


SAMPLE_GLOSSARY = """# 测试工作流程

## 一、前言

正文内容。

## 八、全流程符号、代号与缩写统一检索词典

### 8.0 消歧表

| 易混代号 | 冲突语境与各含义 | 所属章节 | 推荐写法 | 详表 |
| :--- | :--- | :--- | :--- | :--- |
| `R1` | 流程或飞品约束 | 第 3 章 | `R1` 飞品门禁 | 表 8.1 |

### 8.1 专题表

| 标准符号 / 代号 | 代码键与检索别名 | 所属章节 / 状态 | 详细含义与通俗解读 | 单位 / 范围 |
| :--- | :--- | :--- | :--- | :--- |
| $\\Lambda_o$ | `Lambda_o`, `m_wing_HL`, $h_L$ | 第 3–5 章 / 现行 | 外翼前缘后掠角 | $[57.17^\\circ, 68.90^\\circ]$ |
| `D3_01`–`D3_04` | `D3_01`, `D3_04`, `S0_v2` | 第 5 章 / 现行 | D3 候选硬件 | 4 组 |
| `PM_S_star_*` | `PF_S_star`, `PM_S_star_*` | 第 4–5 章 / 现行 | 第 4 章采用外形 | 6 组 |
| `C1`–`C5b` | `C4p`, `C5a`, `C5b` | 第 5 章 / 现行 | 控制谱系 | 7 路 |
| $K_A$ | `K_A`, `J_C`, $\\mathrm{SR}_{\\mathrm{aw}}$, $t_{90,\\phi}$, $L_{\\mathrm{peak,el}}$, $P_{F,A}^{R*}$, $\\zeta_{\\mathrm{ol},i}$ | 全流程 / 现行 | 气动与应力比 | 无量纲 |
| `SOL 101/103/144/145` | `SOL145`, `sub6 / sub7` | 第 4–5 章 / 现行 | 求解器与网格 | 4 序列 |
| `qF_over_qnom` | `qF_over_qnom`, `r1_quality` | 第 5 章 / 现行 | 动压比与飞品门禁 | $\\ge 1.44$ |
"""


class TestGlossaryCoverage(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self.glossary_path = self.tmp_dir / "workflow.md"
        self.glossary_path.write_text(SAMPLE_GLOSSARY, encoding="utf-8")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_parse_glossary_ranges_wildcards_and_math(self) -> None:
        index = checker.parse_glossary(self.glossary_path)
        self.assertGreaterEqual(index.raw_entries_count, 8)
        for token in (
            "R1",
            "Lambda_o",
            "m_wing_HL",
            "h_L",
            "D3_01",
            "D3_02",
            "D3_03",
            "D3_04",
            "S0_v2",
            "PF_S_star",
            "PM_S_star_Ma4p0",
            "C4p",
            "C5a",
            "K_A",
            "SR_aw",
            "SOL145",
            "SOL 144",
            "sub6",
            "sub7",
            "qF_over_qnom",
            "r1_quality",
        ):
            self.assertTrue(index.contains(token), f"Expected registered token: {token}")
        self.assertEqual(index.prefixes, ("PM_S_star_",))
        self.assertTrue(index.contains("zeta_ol,j"))
        self.assertTrue(index.contains("C1–C5b"))
        self.assertTrue(index.contains("sub6/sub7"))
        self.assertFalse(index.contains("NEW_UNREG_CODE"))
        self.assertFalse(index.contains("D3_99"))

    def test_scan_passes_when_all_tokens_registered(self) -> None:
        index = checker.parse_glossary(self.glossary_path)
        report = self.tmp_dir / "clean_report.md"
        report.write_text(
            "# 报告\n\n"
            "见 [AGENTS.md](AGENTS.md) 与 `mesh_validation.json`。\n"
            "在 `D3_02`、`PM_S_star_Ma12p0`、`C1–C5b`、`C5a`、`sub6/sub7` 与 `SOL 145` 下，"
            "$K_A = 1.12$、$\\Lambda_o = 67.3^\\circ$、$\\mathrm{SR}_{\\mathrm{aw}} = 0.45$、"
            "$t_{90,\\phi} = 2.6\\ \\mathrm{s}$、$L_{\\mathrm{peak,el}} \\le -6\\ \\mathrm{dB}$、"
            "$P_{F,A}^{R*}$、$\\zeta_{\\mathrm{ol},j}$ 与 `qF_over_qnom`、`r1_quality` "
            "均通过（MATLAB、SHA-256、2024-T3）。\n",
            encoding="utf-8",
        )
        missing = checker.scan_markdown_file(report, index)
        self.assertEqual(missing, {})

    def test_scan_flags_unregistered_code_acronym_and_math(self) -> None:
        index = checker.parse_glossary(self.glossary_path)
        report = self.tmp_dir / "dirty_report.md"
        report.write_text(
            "# 报告\n\n"
            "引入未登记缩写 XYZQ、未登记字段 `custom_unreg_key` 与未登记符号 $Q_{\\mathrm{ghost}}$。\n"
            "```python\n"
            "IGNORED_IN_CODE_BLOCK = 1\n"
            "```\n",
            encoding="utf-8",
        )
        missing = checker.scan_markdown_file(report, index)
        self.assertIn("XYZQ", missing)
        self.assertIn("custom_unreg_key", missing)
        self.assertIn("Q_ghost", missing)
        self.assertNotIn("IGNORED_IN_CODE_BLOCK", missing)

    def test_cli_exit_codes_and_json_output(self) -> None:
        clean = self.tmp_dir / "clean.md"
        clean.write_text("使用 `C5a` 与 `D3_03` 验证 $K_A$。\n", encoding="utf-8")
        dirty = self.tmp_dir / "dirty.md"
        dirty.write_text("出现未登记代号 `Z9_unknown`。\n", encoding="utf-8")
        json_out = self.tmp_dir / "out" / "audit.json"

        rc_list = checker.main(["--glossary", str(self.glossary_path), "--list-registered"])
        self.assertEqual(rc_list, 0)

        rc_pass = checker.main(["--glossary", str(self.glossary_path), str(clean)])
        self.assertEqual(rc_pass, 0)

        rc_fail = checker.main(
            [
                "--glossary",
                str(self.glossary_path),
                "--json-out",
                str(json_out),
                str(dirty),
            ]
        )
        self.assertEqual(rc_fail, 1)
        data = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertEqual(data["status"], "UNREGISTERED_TOKENS_FOUND")
        self.assertIn("Z9_unknown", data["unregistered_tokens"])

        rc_ignored = checker.main(
            [
                "--glossary",
                str(self.glossary_path),
                "--ignore",
                "Z9_unknown",
                str(dirty),
            ]
        )
        self.assertEqual(rc_ignored, 0)

        rc_bad = checker.main(["--glossary", str(self.tmp_dir / "nonexistent.md"), str(clean)])
        self.assertEqual(rc_bad, 2)


if __name__ == "__main__":
    unittest.main()
