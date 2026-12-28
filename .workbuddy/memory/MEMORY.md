# Qwen3-TTS-GGUF 项目长期记忆

## 硬件与运行时（开发机）
- GPU：**AMD Radeon RX 6750 GRE 10GB**（`uma: 0`，独立显存，约 384 GB/s）。**本机没有 NVIDIA 卡**，`nvidia-smi` 不存在
- llama.cpp 后端：`inference/bin/` 只有 **Vulkan**（`ggml-vulkan.dll`），无 CUDA / HIP
- onnxruntime：`onnxruntime-directml==1.24.4`，可用 provider 只有 `DmlExecutionProvider` 和 `CPUExecutionProvider`
  → "GPU" provider 实际落到 **DirectML**；Decoder 跑在子进程 `workers/decoder.py`
- 模型：talker `q5_k` 1006MB / predictor `q8_0` 151MB / decoder+codec_enc+spk_enc 为 fp16 ONNX

## 性能结论（已实测，勿重复调研）
**单路慢的根因 = Predictor 每次 `llama_decode` 在 Vulkan 上约 9.6 ms 固定开销**
- Predictor 每帧固定 16 次串行 decode（1 次 prefill + 15 步自回归），**调用次数与并发路数无关**
- 该开销与 batch 内 token 数几乎无关：1 token = 9.70 ms，2 = 9.84，16 = 12.50，512 = 64.39
  → 16 次「1 token」调用 155.22 ms vs 1 次「16 token」调用 12.50 ms，差 12.4x
- 与 `n_ctx` / `n_batch` / `embeddings` / `flash_attn` **无关**（参数 A/B 全部无效）
- 不是算力、不是显存带宽、不是跨模块拷贝、不是 DML/ONNX 干扰
- 单路 RTF ≈ 9.6 ms × 16 × 12.5 fps ≈ 1.9，被此固定开销钉死

**两条提速路线**
1. **多路批量**（`BatchRunner`，多路 lockstep）：同一批 16 次调用服务 N 路
   → 每路 RTF：B=1 = 1.965，B=16 = 0.208，B=32 = 0.135
2. **单路：Predictor 放 CPU**：每次调用 4.6 ms（vs Vulkan 9.8 ms）→ 端到端 RTF 2.06 → 1.03
   - 开关：`TTSEngine(predictor_use_gpu=False)` / `ServerApi.py --predictor-cpu`
   - **批量场景不要开**（那时固定开销已被摊薄，GPU 更划算）

## 踩坑与约定
- **任何 decode 探针必须断言返回码 `rc == 0`**。llama.cpp 在位置不连续时会拒绝整批
  （`init: ... required that Y = X + 1` → `decode: failed to initialize batch`，ret = -1），
  否则量到的是"失败调用"的耗时，数据全是假的（本项目 `54-Probe-Logits-Latency.py` 就踩过）
- 自回归步进的位置必须**连续递增**：prefill 2 token 占 pos 0/1，后续第 cs 步起始 pos 用 `cs + 1`
- 每次 `llama_decode` 后若立即读输出（`get_logits_ith` / `get_embeddings`），等待就发生在读的那一步；
  若隔了几十毫秒再读，则接近零成本（talker 的 logits 读只要 12.5 µs 就是这个原因）
- `encoder.py` 的 `CodecEncoder` / `SpeakerEncoder` **硬编码 `CPUExecutionProvider`**（第 13/47 行），
  GUI 的 ONNX provider 选择器对它们无效 —— 已知疏漏，未修
- 文档 `CLAUDE.md` / `readme.md` 里 "Encoder/Decoder: ONNX Runtime (DirectML/Cuda)" 的描述与实际一致，
  但没提"编码器走 CPU"这一层

**ORT 包冲突（已核实，勿再调研）**
- `onnxruntime-directml` 与 `onnxruntime-gpu` 的 **顶层包目录同名，都是 `onnxruntime`**
  （本机 `onnxruntime_directml-1.24.4.dist-info/top_level.txt` 内容就是 `onnxruntime`；
   RECORD 显示它往 `onnxruntime/capi/` 写 `onnxruntime.dll` / `onnxruntime_pybind11_state.pyd`）
  → **同时装 = 后装覆盖先装的 DLL**，二者不可共存
- **Vulkan 加速与 ORT 完全无关**：它来自 `inference/bin/ggml-vulkan.dll`（54MB），
  由 llama.cpp backend registry 运行时动态加载（`llama.dll` 内 grep 不到 `ggml-vulkan.dll` 字符串，非链接依赖）
  → 换 ORT 包 **不会** 让 ggml-vulkan 失效
- 本机重装 CUDA 版也无用：无 NVIDIA 卡，`CUDAExecutionProvider` 不会出现
- 真正的"GPU 挂掉"风险在**设备层**：多运行时并发访问同一块 AMD 卡会触发
  `GetDeviceRemovedReason`（曾在主进程 + decoder 子进程各开 DML 会话时复现），
  崩溃表现容易被误读为"Vulkan 不行了"

## 诊断脚本
- `53-Profile-Breakdown.py`：全链路插桩归因（`--compare A B` / `--no-mask`）
- `55-Probe-Decode-Scaling.py`：`decode` + 首次读 logits 随批大小变化
- `56-Probe-Ctx-Params.py`：context 参数 A/B
- `57-Probe-Token-Scaling.py`：单次调用内 token 数扫描（判定固定开销 vs 算力）
- `58-Probe-Predictor-Backend.py`：Vulkan vs CPU 后端对比
- `59-Test-ServerApi-Flow.py`：复刻 ServerApi 单请求流程并拆分固定开销

## 2026-12-22 新增：字幕配音 GUI（dubbing 包）
- 新增 `63-GUI-Dubbing.py`（ttkbootstrap 桌面客户端）+ `dubbing/` 包，复刻 C# 项目 `D:/code/gpt-sovit-srt` 的全部界面功能，配音改为**直接本地调用引擎**（`engine_bridge`），不走 HTTP。
- 用户明确：**不要模型列表**（GPT-SoVITS 训练模型已不用），只用**参考音频克隆**。
- 模块：`app_paths/app_config/srt_parser/audio_tools/audio_merger/record_service/word_replacement/chinese_number/engine_bridge/player/dubbing_service`，均从 C# 逐文件移植。
- 端到端已验证：2/2 条配音成功（时长校正偏差 0.000s），合成时间轴推算与实测 0 样本误差，GUI 构建/表格填充/启动均正常。
- 启动：`.venv/Scripts/python 63-GUI-Dubbing.py`

### 关键纠错（勿再重复踩坑）
1. **真实端到端 RTF ≈ 0.39**（53 号剖析：5.68s 音频墙钟 2.23s），不是 MEMORY 上文写的 1.9。1.9 是孤立 predictor 模块冷启动测量（60 号探针模式），非真实工作流。
2. **`--predictor-cpu` 是负优化**：端到端实测 GPU RTF 0.473 vs CPU 1.265（慢 2.7×）。`start_api.bat` 里的该参数应去掉。上文"predictor 放 CPU 更快"是模块级测量结论，端到端相反。
3. **`GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` 是负优化**：60 号探针显示 predictor 模块 5.8× 提速，但端到端剖析显示 logits 读取从 637µs 恶化到 8985µs（14×），RTF 从 0.392 恶化到 1.977。社区（RX 7900）的 7× 提速不适用于本项目工作负载。
4. **模块级测量 ≠ 端到端**：60/61/62 号探针的结论均被端到端推翻，优化判断必须用 53 号全链路剖析。

### 偶发「无限生成」bug（用户确认）
- 现象：合成到 max_steps=300 帧（≈24s 音频）不收敛，偶发；用户经验是**微调温度即可绕开**。
- 触发：与特定参考音频 + 采样组合有关（如 `output/api_test_1.wav` 必现；`D:/ref_audio/女_台湾.wav` + 参考文本正常）。ServerApi 的 `/tts` 现场提取路径同样有此 bug。
- 应对：`engine_bridge.synthesize()` 已内置自动重试（检测 300 帧→微调温度+换种子，最多 4 次），重试耗尽返回 None 让该条跳过。
- 建议用户：参考音频**务必填参考文本**（json 里有），能显著降低触发概率。

### 2026-12-22 补充：角色映射修复 + 字典/字幕生成 Tab
- **角色映射 bug 修复**：`_load_srt` 现在用当前字幕的角色**重建** `role_rows`（从 config.role_settings 继承映射），不再把 126 个历史角色全填进表格。与 C# 版 LoadSrt 行为一致。
- **字典维护 Tab**：底部 Notebook 新增「字典维护」，Treeview 增删改 + 双击单元格编辑 + 保存 dict.txt，替代记事本。
- **字幕生成 Tab**：移植 `D:/code/srt-helper` 的 SubtitleGeneratorV2 到 `dubbing/subtitle_generator.py`（长文本→多角色 SRT，角色识别/继承/标点智能切分）。修了原版正则跨行 bug（`[^:：]` → `[^:：\r\n]`）。
- 移植时注意：原 C# 版 `ExtractLineStartNames` 用 `RegexOptions.Multiline` + `[^:：]+` 跨行匹配有 bug，Python 版已修正。

### 2026-12-22 补充：模型目录设置 + 字幕生成「保存并加载」
- **模型目录可配置**：`AppConfig.model_dir`（默认 "model-base"），GUI 顶部第 1.5 行有输入框+浏览按钮，配音时用 `cfg.model_dir` 传给 `svc.run()` → `engine_bridge.get_engine()`。
- **engine_bridge 目录切换**：`get_engine(model_dir=None)` 默认复用模式（内部 get_voice/synthesize 无参调用不会误重建）；显式传不同目录时自动 shutdown 旧引擎+清音色缓存+重建。`shutdown_engine()` 重置 `_engine_model_dir`。
- **字幕生成 Tab 新增「保存并加载字幕」按钮**：保存 SRT 后调用 `_load_srt(path)` 载入配音工作区（字幕表+角色映射+记录），并 `self.bottom_nb.select(0)` 切回日志Tab。底部 Notebook 改为 `self.bottom_nb`（实例属性）。

### 2026-12-22 晚间重要纠错：GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM 真实语义 + 自动播放 bug
- **【推翻下午结论】** `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM` 的正确用法是**显式设为 "0"**（快路径），不是"千万别用"。
  - 实测（53号剖析，DML）：**未设置** → predictor 读 logits 9000µs/次、RTF **1.97**；**=0** → 476µs/次、RTF **0.47**（4×）；=1 → 慢路径（负优化，下午测的正是这个）。
  - 即：**unset 和 =1 都走慢路径，只有显式 =0 才走 host-visible 快路径**。这是反直觉点，下午把"=1 负优化"错误推广成"整个变量是负优化"。
  - 下午测出 baseline RTF 0.39 时 shell 里恰好设过 =0；后来 unset 了就掉回 1.97，表现为"优化打回原型"。
  - **已固化**：`dubbing/engine_bridge.py` 模块顶部 `os.environ.setdefault("GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM", "0")`（在 ggml-vulkan.dll 加载前执行）。GUI 链路实测无 shell 变量时 RTF 回到 0.50。ServerApi 若走 bridge 同样生效；若独立跑 ServerApi.py 需自行保证该变量=0。
- **自动连播 bug 修复**：`dubbing/player.py` 原用 `sd.get_stream().get_position()`，**sounddevice 0.5.6 的 OutputStream 没有该方法**，抛 AttributeError 被 except 吞掉 → 音频根本不播放。改为 `sd.play(data, samplerate=sr, blocking=True)`（内部走 wait()）。

### 2026-12-22 补充：自动连播彻底修复 + RTF 显示 + 模型加载/卸载按钮
- **自动连播真凶（第二个坑）**：`WavQueuePlayer._paused` 语义反了。`threading.Event()` 初始 unset，而 worker 用 `_paused.wait()` 会阻塞；`resume()` 又是 `clear()`，导致永远阻塞无声。修复：`__init__` 里 `_paused.set()`（set=允许播放），`pause()→clear()`、`resume()→set()`、`stop()→set()`。上次只改 blocking=True 没解决，这次才是根因。验证 `_current` 持续非 None = 真出声。
- **RTF 显示**：状态栏加绿色 RTF 标签；`dubbing_service.DubProgress` 新增 rtf/elapsed/audio_sec 字段，`run()` 累计推理耗时（synthesize 计时，不含引擎加载）与音频时长，进度回调带 RTF；GUI 队列 `progress` 分支更新标签。端到端实测 RTF 正常（冷启 0.65~0.77，热态更低）。
- **模型加载/卸载按钮**：模型目录行加「加载模型」「卸载模型」+ 状态标签。`engine_bridge.is_loaded()` 查询状态。`_load_model` 后台线程加载（已加载则跳过）、`_unload_model` 手动卸载；配音前未加载会自动加载（svc.run 内 get_engine）；停止配音不卸载；仅手动卸载或 `_on_close` 关闭应用才卸载。dub_done 后 `_sync_model_state()` 同步按钮。

### 2026-12-22 新增：GUI 打包 exe（build_exe.py）
- `build_exe.py` 一键打包：`<venv>/python build_exe.py` → `dist/Qwen3-TTS-Dubbing/Qwen3-TTS-Dubbing.exe`（onedir，21MB exe + 340MB _internal）。
- 说明文档：`打包说明.md`。
- 关键处理（勿踩坑）：
  1. **onedir 不用 onefile**：97MB bin/ DLL + multiprocessing spawn，onefile 慢且易失败。
  2. **bin/ 作为 data 文件**打到 `_internal/qwen3_tts_gguf/inference/bin/`（llama.py 用 `__file__/bin` 定位 DLL，4 个核心 DLL 已验证可 ctypes 加载）。
  3. **模型外置**：model-base 2.3GB 不打包，GUI「模型目录」指定；frozen 下相对路径按 exe 目录解析（`63-GUI-Dubbing.py` 的 `_resolve_model_dir`）。
  4. **frozen 路径**：`app_paths.py` 检测 `sys.frozen`，config/dict/record/output 定位到 exe 所在目录（不进 _MEIPASS）。
  5. **multiprocessing**：入口 `multiprocessing.freeze_support()`；workers/decoder/speaker/recorder 加进 hidden imports（PYZ 已确认）。
  6. spec 模板的 hiddenimports 必须用 `{hidden}` 不用 `{hidden!r}`（后者会把列表变成字符串导致打包失败）。
- 已验证：exe 真实启动显示窗口、8s 无崩溃、DLL 可加载、workers/dubbing 模块在 PYZ 内。

### 2026-12-23 优化批次：UI 重构 + 视频合成整合 + 多项交互修复
- **开始序号自动推进**：`_load_srt` / `_dub` / `dub_done` 调 `_auto_set_start_index()`：存在未配音字幕时把开始序号设为第一个未配音字幕行号；全部完成时不改开始序号（保留用户设置）。
- **声音选择**：角色表单击「参考声音」列弹出 `VoicePicker`（带搜索过滤的 Toplevel，默认选中当前音色），解决原 CellCombo 下拉难点选；单击「启用」列切换启用状态。
- **模型状态同步**：`_root_after_loop` 每 80ms 调 `_sync_model_state()`（带缓存，只有变化才 configure）；`_dub` 未加载时先把标签设「模型 加载中…」并禁用加载按钮；配音自动加载完成后自动变「已加载」、卸载按钮可用。
- **字幕生成保存联动**：`_gen_save_srt` / `_gen_save_and_load` 先调 `_gen_subs()`（返回 bool）自动生成再保存。
- **自动播放**：`player.py` 重写为 `_enabled`/`_shutdown` 语义；`set_enabled(False)` 立即 `stop_playback()`（`sd.stop()` + 清队列），`add_audio` 在禁用时直接丢弃；`_on_autoplay_toggle` 立即生效；`_dub` 始终传 player（内部按 enabled 判断）；`_stop` 也会停止当前播放。
- **视频合成整合**：新增 `dubbing/video_merger.py`（移植 srt-video-merger：build_segments 同角色连续行合并、filter_segments_by_range、ffmpeg 分段渲染（源短则循环、长则取中段 40% 偏移）、concat 合并）。GUI 新增「视频合成」页签（角色视频映射表 + 选择/清除/目录匹配/添加角色 + 分段合成/合并视频）。配置新增 `character_videos`；记录文件 `record/<name>.vrec`（JSON，与音频 .rec 分开）；分段存 `record/<stem>_video/`，输出 `output/<stem>_merged.mp4`。音频合完成后 `_load_rule_srt_after_merge()` 自动把 `output/<stem>_rule.srt` 加载到视频页签。
- **UI 重构**：`63-GUI-Dubbing.py` 重写为 4 页签（配音工作台/字幕生成/视频合成/字典维护）+ 底部日志；冷门设置（模型目录/ffmpeg/语言/默认角色/区间/静音/间隔/严格时长/最高提速/自动播放/采样参数/导入记录）收进「设置」子窗口；参考音频管理改为 `RefAudioDialog` 弹窗（可编辑参考文本）。新增 config 字段 `autoplay`、`character_videos`。
- **Logo**：`make_logo.py` 用 PIL 生成 `assets/logo.png / logo_64.png / logo.ico`（渐变圆角+波形），窗口图标与标题栏 logo 均使用；`build_exe.py` 已加入 `assets` 数据和 `dubbing.video_merger` hidden import。

### 2026-12-23 晚间修复批次：开始序号/温度重试/字幕编辑/清新皮肤
- **开始序号尊重手动设置**：`start_var` 加 write trace 与 `_start_index_manual` 标记；用户手动改过之后，`_auto_set_start_index(force=False)` 不再覆盖（配音开始/结束都尊重）；`_load_srt` 换字幕时重置标记并 `force=True` 自动定位到第一个未配音行。
- **异常字幕按温度 0.6~1.0 重试**：`dubbing_service.run` 每条先用配置温度，失败（异常/空音频/300帧卡死/时长异常）后按 0.6、0.7、0.8、0.9、1.0 每次 +0.1 逐个重试（`engine_bridge.synthesize(max_retries=0)` 关闭内置重试避免嵌套）；全部失败才汇总弹一次 `on_error`，不再 `break` 中断整批，跳过该条继续后续。
- **字幕条目直接编辑**：`SubtitleEditDialog`（角色 Combobox + 多行文本）+ 双击 `sub_tree` 的「角色」/「文本」列触发；`srt_parser.update_item()` 按原始行结构替换文本行，保留序号/时间轴/编码(BOM)/行尾格式；改后清除该条旧配音记录与分段 wav、刷新角色映射与视频页签。注意 `_read_all_lines` 改用 utf-8-sig 避免 BOM 导致首条解析失败；`update_item` 用 `newline=""` 写回。
- **清新皮肤**：主题 `cosmo` → `minty-light`，硬编码提示色改薄荷灰绿系；`make_logo.py` 渐变改薄荷绿(#34d399)→湖水青(#0d9488)并重新生成 assets。
- **打包**：`build_exe.py` 新增 `--no-clean`（跳过 rmtree，避免沙箱批量删除拦截，由 PyInstaller 直接覆盖）。

### 2026-12-23 补充：配音与视频合成状态/停止按钮完全解耦
- 原 `_set_busy` 同时禁用 `video_action_btns`，且 `_video_segment`/`_video_merge` 复用 `self.cancel_event` 与 `self.busy`，导致配音进行中无法点分段合成、甚至互相覆盖取消事件。
- 改为：`self.video_busy` + `self.video_cancel_event` 独立；`_set_busy` 只管配音/音频合成按钮，`_set_video_busy` 只管视频按钮；视频页签新增独立「■ 停止视频」按钮（`_video_stop` 设视频取消事件 + `video_merger.cancel_active()` 终止当前 ffmpeg 子进程）。
- `vprogress` 只更新 `video_status_var`，不覆盖配音进度条与状态栏；`_on_close` 同时取消视频并终止 ffmpeg。
- `video_merger._run_tool` 改为 Popen + 模块级 `_active_proc`，新增 `cancel_active()` 即时终止 ffmpeg/ffprobe。
- 打包到 `dist_v4/Qwen3-TTS-Dubbing/Qwen3-TTS-Dubbing.exe`（避开旧目录批量删除拦截）。
