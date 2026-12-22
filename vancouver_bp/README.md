# 本地 CDdata1 的 BP / FFBP 实验

10 月 31 日的实验读取项目原有 `CDdata1.mat`，沿用 `RADARSAT.m` 中的 RADARSAT-1 等效模型。当时尚未取得教材原盘，`results/provenance.json` 保留当时的来源记录。

## 11 月 4 日原盘复核与无 PGA 全景对照

按[教材作者的 CEOS 读取说明](https://sar.ece.ubc.ca/SAR_Book/)解码[教材光盘镜像](https://github.com/highskyno1/Appendix-CD-of-Digital-Processing-of-Synthetic-Aperture-Radar-Data/tree/8a4e7d3211e5db0b6666f5eeee371c8a4e1a5889/CD_data)后，逐点核实本地 MAT 对应英吉利湾的第 7769 至 9496 条方位线、第 1 至 3200 个距离单元（从 1 计数）。5,529,600 个复数样本全部一致。完整回波保存在本机 `vancouver_bp/data/dat_01.001`，SHA-256 为 `41977a07771f6e8cbf1affb48b54a321ffdeaac62038474b3efe997f9a76910b`。

- [距离截取对照](results/crop_audit/ceos_crop_control.json)比较同一批脉冲在 3200 与 9288 个距离单元下的线性匹配滤波结果。
- [方位模糊对照](results/frequency_audit/ambiguity/ambiguity_comparison.png)比较固定 1728 脉冲、固定 705 脉冲与随目标移动的 705 脉冲孔径。
- [连续全景](results/whole_scene/whole_scene.png)与[机场](results/whole_scene/airport.png)比较同一网格上的直接 BP 与距离–多普勒算法。完整原盘按逐脉冲记录补偿接收增益，两种算法均使用无 PGA 的等效直线几何。

从项目根目录可复现这些对照。全景程序会为四倍距离插值创建约 5.8 GB 临时缓存，可用 `--cache` 指定位置。

```bash
python vancouver_bp/range_crop_audit.py
python vancouver_bp/ceos_crop_control.py
python vancouver_bp/frequency_audit.py --ambiguity-audit --out vancouver_bp/results/frequency_audit/ambiguity
python vancouver_bp/scene_pair.py vancouver_bp/data/dat_01.001
```

## 10 月 31 日片段实验的复现

成像使用全部 1728 脉冲，不采用 PGA、附加相位估计或已有自聚焦轨迹。原始文件和既有 BP/FFBP 核心未修改。

从项目根目录运行：

```powershell
python vancouver_bp/validate.py
python vancouver_bp/quality.py --selfcheck vancouver_bp/results/quality_selfcheck.json
python vancouver_bp/run.py overview
python vancouver_bp/targets.py scout --count 6
python vancouver_bp/targets.py scout --offset 6 --count 6
python vancouver_bp/finalize.py --final-only
python vancouver_bp/build_report.py
python vancouver_bp/check_no_pga.py
```

主结果为 `results/REPORT.md`、`quality_table.csv`、`target_metrics.json` 和原始复图 NPZ。汇报仅使用最终无PGA成像及指标。

结果中的距离轴是斜距，方位轴是目标处局部等斜距切向米制坐标。半功率 IRW 为未标定强散射点的表观响应宽度；PSLR/ISLR 使用明确的一维首极小主瓣和有限积分窗，不能直接当作角反射器系统标定结果。

汇报稿为 `results/REPORT.md`，PDF为项目 `output/pdf/BP与FFBP成像实验报告.pdf`。PDF使用配套工作区Python运行 `vancouver_bp/render_meeting_pdf.py` 生成。

`check_no_pga.py` 从本地MAT独立重建距离压缩，核对CPU/GPU零附加相位和固定轨迹，重算两个局部BP/FFBP与整场FFBP，并以独立CPU BP抽检整场256个像素。核查通过不认证该MAT生成前的未知处理历史。运行时若出现非零附加相位或改变轨迹，成像器会立即拒绝执行。
