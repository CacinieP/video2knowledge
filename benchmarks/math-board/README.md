# 数学板书关键帧对照实验

## 运行

Python 3.11+。视频模式另需 ffmpeg/ffprobe。外部 OCR 可用本地任意引擎。以下命令在解压后的目录运行。

```bash
python -m pip install -r requirements.txt
python bench.py out/perfect --video
python verify_video.py out/perfect
python bench.py out/corrupt --ocr corrupt
python bench.py out/sparse --step 24
python bench.py out/sparse-shifted --step 24 --phase 12
# 需安装 Tesseract 和 eng 数据。也可换成双方各自的 OCR 导出。
python bench.py out/tesseract --ocr tesseract
python bench.py out/replay --ocr-json out/tesseract/ocr.json
```

每个输出目录包含 16 段 10 秒、4 fps 的序列。固定初始状态，分别改一个正负号、指数、下标、不等号方向或分数分母。短事件在源时间 3.00–3.50 秒出现后恢复。对照含光标、遮挡、轻微亮度及位置漂移，以及无公式的近空白帧。clean 与 noise 同用预定公式。默认渲染为合成印刷体，FFV1 视频用于逐像素校验。真实板书扩展应加入手写、JPEG/H.264 压缩、拍摄抖动、字幕覆盖与更短事件，冻结阈值后独立验收。

## 四组基线

| 方法 | 判定依据 | 模型调用计数口径 |
|---|---|---|
| 全局 dHash | 9×8 灰度图做相邻像素比较，64 位汉明距离超过阈值才保留 | 保留帧各记一次下游 OCR |
| 局部变化 | 48×48 分块，灰度差超过 25 的像素数取块间最大值 | 保留帧各记一次下游 OCR |
| OCR 相似度 | 去空白、大小写折叠，SequenceMatcher 比值达到 0.9 时丢弃 | 采样帧各记一次，丢弃也计入 |
| 符号级差异 | 比较有序 token，保留数字、大小写、运算符及 Unicode 上下标 | 采样帧各记一次，丢弃也计入 |

各门控使用上一张保留的帧作锚点；全留法给出采样上限。比较表中的前置方法假定每张保留帧单独 OCR 一次。默认与故障注入档的调用数为策略计数。Tesseract 和外部回放先为所有帧统一取得 OCR，策略计数仍模拟部署时发生的请求。符号规则比较整段 OCR，普通文字变化也会触发，且无法从已经漏掉负号的 OCR 结果中恢复负号。评分要求独立公式行的 token 严格一致，外部 LaTeX 或多行分式可由双方共同定义固定转换规则并记录其版本。

## 评分与复用

- **采样、保帧、识别。** 按预标注事件窗口核对是否有采样、是否有保留、保留帧中是否至少一次识别出精确公式。另算原式与改式都留住的成对覆盖。脚本输出逐帧决策和各门控漏检的片段 ID。近空白帧的非空输出与纯扰动重复帧单列。所有评分均按规则执行，无 LLM Judge。
- **成本。** 主比较用相同输入帧。扫全局和局部门槛，报告给定调用预算下的召回，也报告给定召回下的最少调用。接入真实后端时分别记录 OCR、VLM、回溯及失败重试次数，批处理另记批次和图像数，并记录模型版本、设备、延时及实际 token。固定采样和缓存条件再对比。
- **时间证据。** 每帧绑定 clip、frame_id、源 PTS、PNG SHA-256。脚本统计保留帧文件校验成功数和关键变化首次保留的最迟延时。视频检查器通过 FFmpeg 解码验证源 PTS 与像素。接入项目后，再逐条根据项目输出时间回寻原帧，记录未命中、歧义及 P95 绝对误差。区分源媒体时间、录制时间、音频还原坐标和回溯请求时间。
- **CourseBatch 独立验证。** 先对同一份 PNG 缓存离线跑筛选，避免把采集覆盖混进比较。再通过自有测试播放器跑实际扩展，比较约 6 秒的截图检查节奏以及更密的候选缓存，测试 1×、2×、暂停、回看和分段。capture_fixture.json 可用于适配器单测，它合成第二段向后拖动后的重复源时间。检查按 courseId、part、截图 id 唯一定位，原课跳转用 mediaTime。实际扩展采集测试可将 FFV1 转为浏览器支持的 MP4，并对压缩版另建帧清单。
- **video2knowledge 独立验证。** 用生成的视频跑 interval、dedup 和 dedup+OCR appeal，在独立输出目录记录 frames.json 的 frames/suspects、实际 OCR 请求以及最终产物的证据时间。当前脚本只复用 #28 的相似度规则并建立简化像素门控，不包含仓库的稳定帧选择、尾帧回溯、帧数上限和 JPEG 提取重试。验证回溯可增加“短改动后复原”与“改动持续到片段末尾”成对条件，统计漏检恢复数、额外请求与等待时间。
- **阈值选择。** 当前 16 段是可重现的冒烟样本。正式比较应用按公式模板和视频来源拆分的调参与冻结测试集，报告符号类别、干扰类型、事件时长和采样相位分层结果，再做同预算比较。

## 核对的实现

- [CourseBatch v0.4.1](https://github.com/lij09406-bit/CourseBatch/blob/main/README.md) 与 [采集格式](https://github.com/lij09406-bit/CourseBatch/blob/main/CAPTURE.md)。
- [video2knowledge 抽帧实现](https://github.com/CacinieP/video2knowledge/blob/main/scripts/extract_frames.py) 与 [OCR 调用及回溯门控](https://github.com/CacinieP/video2knowledge/blob/main/scripts/mm_caption.py)。
- [#28 公式帧静态风险](https://github.com/CacinieP/video2knowledge/issues/28) 与 [#30 近空白帧残留问题](https://github.com/CacinieP/video2knowledge/issues/30)。
