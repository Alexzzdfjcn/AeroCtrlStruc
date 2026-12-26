# `check_glossary_coverage.py` 使用说明

`check_glossary_coverage.py` 是面向全项目文档与分析报告的**纯 Python 标准库只读巡检脚本**：自动解析[气动-结构-控制一体化设计工作流程.md](E:/Project/PanxDissertation/大论文/大论文笔记本/气动-结构-控制一体化设计工作流程.md)第八章《全流程符号、代号与缩写统一检索词典》中登记的全部数学符号、工程代号、专业缩写、范围展开项与前缀通配键，扫描目标 Markdown 报告或目录，列出所有未在总词典中登记的领域符号、简写代号与高频字段键名。

本脚本不调用任何外部求解器，无交互式菜单，默认不写入任何文件。

## 1. 运行环境与路径解析

- **Python 解释器**：`D:\anaconda3\envs\pyNastran\python.exe`（仅依赖 Python 标准库，无第三方包要求）。
- **相对路径基准**：所有命令行相对路径均相对当前工作目录解析（建议在仓库根目录 `E:\Project\PanxDissertation\AeroCtrlStruc` 执行）。
- **环境变量与优先级**：
  - `MA37B_GLOSSARY_DOC`：可指定自定义工作流程词典文档路径。
  - 优先级：`--glossary` 命令行参数 > `MA37B_GLOSSARY_DOC` 环境变量 > 源码内置默认路径 `E:\Project\PanxDissertation\大论文\大论文笔记本\气动-结构-控制一体化设计工作流程.md`。
- **源码固定口径（非命令行可调）**：
  - 内置通用非领域白名单（`NON_DOMAIN_ALLOWLIST`）：仅放行通用物理单位（`Hz, MPa, GPa, Pa, kPa, kN, mm, km, deg, rad, dB, kg`）、通用软件/格式/牌号名（`MATLAB, Python, MSC, Nastran, Fluent, Sculptor, Pointwise, CATIA, VNote, JSON, CSV, PNG, PDF, SHA-256, X-37B, 2024-T3`）、通用目录名与标准 LaTeX 格式命令。
  - 自动忽略围栏代码块（```` ``` ```` 内内容）、Markdown 图片/超链接 URL 路径、纯数值/向量字面量、Git/SHA 十六进制串及带文件扩展名的文件名。
  - 默认目标列表（省略 `targets` 时生效）：依次检查第三章、第四章、第五章 v1 章节详解文档与第五章 v2 硬件演化报告（仅扫描其中存在的文件）。

## 2. 命令行参数完整说明

| 参数名及别名 | 类型与写法 | 默认值 | 作用与行为约束 |
| :--- | :--- | :--- | :--- |
| `targets`（位置参数） | 0 个或多个路径（空格分隔） | 省略时扫描 4 份默认章节/阶段报告 | 支持传入单个或多个 `.md` 文件及目录；传入目录时默认仅扫描该目录一级 `*.md` |
| `-g` / `--glossary` | 单个文件路径，不可重复 | 优先读取 `MA37B_GLOSSARY_DOC`，否则取内置工作流程文档路径 | 指定承载统一总词典的 Markdown 文档路径；文件不存在时返回退出码 2 |
| `--section-heading` | 单个字符串，不可重复 | `## 八、` | 定位总词典起始二级标题的前缀，解析范围从该标题起至下一个 `## ` 二级标题或文末；未命中时返回退出码 2 |
| `--recursive` | 无值布尔开关 | 关闭（`False`） | 仅在 `targets` 包含目录时生效；开启后递归扫描子目录中的全部 `*.md` |
| `--no-include-math` | 无值布尔开关 | 关闭（`False`，即默认检查数学符号） | 跳过行内 `$...$` 中的结构化 LaTeX 数学符号校验，仅校验反引号代码键与正文裸缩写/代号 |
| `--ignore TOKEN` | 可重复单值字符串（每次跟一个词条） | 空列表 | 单次运行额外放行的词条（区分大小写）；如需忽略多个词条，须重复使用 `--ignore A --ignore B` |
| `--format` | 枚举 `{text, json}` | `text` | 控制标准输出格式：`text` 为人类可读逐文件汇总，`json` 为机器可解析结构化报告 |
| `--json-out FILE` | 单个输出文件路径 | `None`（默认严格只读不写文件） | 显式传入时将完整 JSON 巡检报告覆写保存到 `FILE`（自动创建父目录） |
| `--list-registered` | 无值布尔开关 | 关闭（`False`） | 打印总词典解析行数、已登记精确键数量与通配前缀并直接退出（退出码 0），不扫描 `targets` |
| `-h` / `--help` | 无值布尔开关 | — | 显示命令行帮助并退出 |

无参数互斥限制；`--list-registered` 生效时忽略 `targets`、`--recursive`、`--no-include-math` 与 `--ignore`。

## 3. 常用命令组合

```powershell
# 1. 默认巡检四份核心章节与第五章 v2 报告（严格只读）
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B check_glossary_coverage.py

# 2. 巡检新写好的单份或多份分析报告
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B check_glossary_coverage.py output/MA37B_RT_Ch5_ASE_v2/results_analysis/Hardware_ASE_Evolution_report.md

# 3. 递归扫描整个目录并输出 JSON 报告到指定文件
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B check_glossary_coverage.py E:\Project\PanxDissertation\大论文\大论文笔记本\章节内容 --recursive --format json --json-out D:\SCRATCH\glossary_audit.json

# 4. 仅检查工程代号与缩写（跳过行内数学符号）并临时忽略特定词条
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B check_glossary_coverage.py docs/ma37b_rt_modeling_conventions.md --no-include-math --ignore TEMP_TAG

# 5. 查看总词典当前解析规模与已登记键清单
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B check_glossary_coverage.py --list-registered

# 6. 运行配套单元测试（零外部求解器调用）
D:\anaconda3\envs\pyNastran\python.exe -X utf8 -B tests/run_tests.py --fast -k glossary -v
```

## 4. 输出状态与退出码

- **退出码 `0`**：全部目标文件均无未登记词条（状态 `PASS`），或 `--list-registered` 正常结束。
- **退出码 `1`**：检出至少 1 个未在总词典登记的领域符号、代号或字段键名（状态 `UNREGISTERED_TOKENS_FOUND`），按文件逐项列出未登记词条及出现行号。
- **退出码 `2`**：命令行参数无效、工作流程文档或词典章节标题缺失、目标文件不存在或目标集合为空。

脚本每次运行均为幂等只读核查；仅在显式指定 `--json-out` 时覆写该 JSON 文件，绝不修改工作流程文档或任何待检报告。
