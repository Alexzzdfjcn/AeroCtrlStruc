# cbaero_native_compat.py 使用说明

本文件是 `batch_max37b_cbaero.py` 自动调用的必要兼容模块，不是独立命令行入口。保留它与批处理脚本在同一目录，无需手动运行或安装额外 Python 包。

## 作用与原因

本机 CBAERO 6.0.5 的 `TRI_LOCATE::MakeTriTree()` 分配搜索指针表后，没有初始化空单元；析构函数又按指针是否为零逐项释放。BAT 环境下可出现非零的未初始化空槽，导致计算及文件输出完成后，在 `TRI_LOCATE` 析构中崩溃。单纯切换 direct/cases 不能可靠消除该问题。

本模块只对程序内白名单中的 Windows x64 可执行文件启用。在本脚本创建的 direct 求解进程中，通过硬件执行断点，在搜索表分配返回、尚未使用时，按实际 `Nx × Ny × Nz` 个指针槽清零。随后继续执行原生求解和原生析构。

- 不修改安装目录中的 EXE/DLL，也不修改进程代码、主控、网格、气动方法、参考量或工况。
- 仅处理本脚本创建的进程；核对程序版本、运行时指令、分配地址和维度后才写入对应的新分配内存。
- 不吞掉普通异常，不跳过原生结束过程；仍返回真实进程退出码，保留原有结束标记、无stackdump、系数表/ADB等验收要求。
- `cases` 的原生子进程不由本模块接管；auto可按既有规则切换到受兼容层保护的direct。单工况auto默认直接采用direct。
- 不支持的程序版本沿用普通启动，不按本机固定地址处理。已知版本的断点部署或检查失败时停止；若工况没有分配该搜索表，则记录未发生分配，不宣称已初始化，仍按原生退出码及完整结果验收。

## Windows CMD 用法

无需单独调用本模块，仍使用当前项目的 BAT，或在 CMD 中运行：

~~~cmd
chcp 65001 >nul
set "DOE_PY=D:\anaconda3\envs\pyNastran\python.exe"
set "DOE_SCRIPTS=E:\Project\PanxDissertation\AeroCtrlStruc\DOE_Calcu_process"
set "DOE_ROOT=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\MAX37B_DOE_BGparam_Delta"
set "DOE_STP=E:\Project\PanxDissertation\ModelDesign\Aerodynamic_calculation\CBAERO\Batch_test\test_1\test_1.stp"
"%DOE_PY%" -B -X utf8 "%DOE_SCRIPTS%\batch_max37b_cbaero.py" --root "%DOE_ROOT%" --setup-template "%DOE_STP%" --resume --solver-mode auto --run
~~~

该命令实际启动求解；只检查时去掉末尾的 `--run`。当前 Delta 批次的入口仍为根目录 `run_cbaero_batch.bat`。

## 日志与结果

兼容启动实际触发时，同名 `.solver.log` 中包含：

~~~text
[native_compat] TRI_LOCATE pointer table initialized (... bytes; #1; nonzero sample=...)
~~~

字节数由本次搜索表维度决定；不是固定写入64 MB。`nonzero sample` 只记录抽样非零槽数量，不输出内存内容。该行仅证明兼容初始化已触发，不等于求解已验收。

完成状态及逐项目兼容方式记录在父级 `results_analysis/analysis_summary.json`。失败现场继续保存在对应项目 `results_analysis/solver_attempts`，不能因为出现结果表就把失败记录改为成功。

调试器存在时，Windows会把无效`CloseHandle`调用额外报告为异常；兼容层仅继续可恢复的首次通知，让API按非调试模式返回错误。二次异常、不可继续异常及访问违例仍交还OS处理，原生退出码和结果验收不变。依据：[Microsoft CloseHandle文档](https://learn.microsoft.com/en-us/windows/win32/api/handleapi/nf-handleapi-closehandle)。

## 本次验证范围

同一个 `MAX37B_DOE_BGparam_0_Da_p10_H10km_Ma0p6` 工况：普通环境、BAT变量环境、较长含空格路径各10次兼容运行，共30次均正常退出，24张必要系数表与原始数值一致；另做原版/兼容版各3次故障对照，原版3次失败、兼容版3次通过。正式目录仅第一个项目单独复跑；不代表其余914个项目已求解，也不表示气动工程精度已验证。

此模块只依赖 Python 标准库。定位问题使用的临时反汇编工具及所有测试副本不属于交付依赖，验证后清理。

Windows接口依据：[DEBUG_EVENT](https://learn.microsoft.com/en-us/windows/win32/api/minwinbase/ns-minwinbase-debug_event)、[AMD64 CONTEXT](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-context)、[调试事件与进程内存接口](https://learn.microsoft.com/en-us/windows/win32/debug/debugging-events)。
