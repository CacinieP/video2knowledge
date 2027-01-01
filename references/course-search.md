# 在本地搜索课程讲解与板书

适用于已有 `merged.json` 的音画融合结果。Python 3.11+ 自带的 SQLite 需启用 FTS5。
索引只用本地数据，既不运行模型，也不改课程文件或批处理检查点。缺少片长时可调用
本机 ffprobe 核对清单所指的本地视频。原视频不在时也能搜索已保存的字幕和画面。

## 建库和查询

将下面三个目录换成本机绝对路径。建议为每个课程根目录单独建一个数据库，
放在本地私有目录，不随项目分发。数据库含字幕、OCR、运行路径和时间信息。

```bash
SKILL_ROOT="/absolute/path/to/video2knowledge"
COURSE="/absolute/path/to/runs/course"
DB="/absolute/path/to/private/course.sqlite3"
PY="$SKILL_ROOT/.venv/bin/python"
[ -x "$PY" ] || PY="$SKILL_ROOT/.venv/Scripts/python.exe"
SEARCH="$SKILL_ROOT/tools/course_search.py"

"$PY" "$SEARCH" index --root "$COURSE" --db "$DB"
"$PY" "$SEARCH" query --db "$DB" --text "容斥原理" --per-lesson --limit 50
"$PY" "$SEARCH" query --db "$DB" --formula 'f(x)=-3x'
"$PY" "$SEARCH" query --db "$DB" --text "证明" --formula 'a₁' --limit 5
```

- `index` 递归读取根目录下的 `merged.json`。独立单视频无需完成标记。
  跳过有 `.failed` 的目录，以及有 `run_manifest.json` 或 `.asr_done` 但缺少 `.done` 的目录。
  建库输出的 `indexed` 按课程文件计，`records` 按可查的画面和独立讲解计。
- 课程新增、移除或重跑后，用相同命令刷新。完整刷新在一个事务中执行，
  解析失败会回滚。同一数据库绑定原课程根目录。换目录请另选新文件。
  查询只读。命中后如发现对应课程文件已变，会跳过旧结果并在标准错误提示刷新。
  新增的内容要刷新后才能搜到。索引不校验原视频或图片的字节是否已被替换。
- `--text` 搜画面 OCR 和关联的讲解，忽略标点和大小写。空格分隔多个必含词。
  `--formula` 只搜画面 OCR，按连续符号匹配，区分大小写、正负和上下标。
  合并 Unicode 减号与 ASCII 短横的写法，不推导公式等价性。
  搜索以负号开头的片段可用 `--formula='-3x'`。
- 两个条件可叠加，需在同一画面及其关联讲解中满足。`--per-lesson` 只取每集排名最高的结果。
  默认最多 20 条，零命中时没有输出。

## 怎样核对证据

每行一条 JSON。将 `source` 相对课程根目录解析，得到对应的 `merged.json`。
`visual.start` 是板书时间，`narration[].start` 是各段讲解时间，单位为秒。
`visual.frame_file` 相对该 `merged.json` 所在目录解析。图像缺失、位于课程树外，
或旧清单无法唯一匹配画面时间时不返回图片路径。保留未配讲解的画面及未配画面的讲解。

优先使用 `visual_index`。旧课只有完整 OCR 文本且仅对应一张画面时才补关联，
标记 `link=unique_ocr`。出现歧义则单独保留讲解并计入 `unresolved`。
`match=weak` 或 `semantic-swap` 需要对照原图和原话。缺少源 PTS 标记时不要承诺帧级精度。

索引丢弃时间为负、倒置、空区间及超出已知时长的记录。
`duration=null` 表示未验证视频上界。片长来自旧版 `subtitles.json` 时仍应回查原片。
`math_review=pending` 表示这一集有冲突线索，报告时提示复核。
`unknown` 表示缺乏正式审查记录，`no_conflicts_reported` 只表示现有报告未列出冲突。
任何检索结果都不能代替原帧或数学验证。
