# B601-RS 腕部相机装配与离线验收

2026-12-20 · 第 9 版装配编译器 · 默认模型 `6ef3290d0bf0`

[完整模型包](B601-RS-wrist-models.zip) · [逐项检测数据](wrist_catalog.json) · [CAD、网格和惯量源数据](../packages/rebot_urdf_studio/src/rebot_urdf_studio/mounts)

## 在 Hub 中换装

1. 放下工件，结束任务、录制和遥控，确认机械臂稳定支撑并失能。在「URDF 硬件装配」选择夹爪、相机，再选兼容支架。无相机时选「不安装腕部相机」。
2. 蓝色部分是支架。图中使用 V13.1 和预设位姿，当前选择的重量与质心由后端预览计算。若有称重结果，可填写分件重量，或单独填写总重。仅有总重时按标称与估算比例分配，质心仍是估算。XYZ 和 RPY 是支架 CAD 原点在 link6 中的绝对位姿，单位 mm、度，留空恢复预设。
3. 点击「生成并应用 URDF / MJCF」。确认新模型编号、校验结果及保存状态。在「3D 数字孪生」的 CAD STL 模式开启「光轴」「光学坐标系」「腕部质心」。蓝色箭头指向相机前方，橙色点表示相机和支架的组合质心。
4. 在「标定与调参」核对重量、质心和装配编号。复核实际安装、线缆和重量，重新验收手眼、重力补偿、静动态辨识、MIT 增益以及专项工作空间。实物与模型一致性、制动能力和现场安全由受监督的真机验收确认。不要将离线结果直接用作真机放行依据。

## 预设参数

|支架|相机|支架估重 g|机身标称 g|合计 g|组合质心 XYZ，link6 下 mm|V13.1 模型|
|---|---|---:|---:|---:|---|---|
|V1 15°|Gemini 2|39.67|98|137.67|55.75, −0.71, 77.09|6ef3290d0bf0|
|V1 15°|D435i|39.67|75|114.67|55.95, −0.81, 74.63|7a9988be4875|
|宽款 30°|Gemini 2|71.03|98|169.03|89.71, −0.34, 46.09|cc48ea2327b0|
|宽款 30°|D435i|71.03|75|146.03|89.03, −0.39, 44.79|10be34faed3d|
|窄款 30°|D405|65.82|58|123.82|92.75, 0.18, 50.75|d7b8fbbfeece|
|窄款 30°|Gemini 305|65.82|68|133.82|94.03, 0.16, 50.94|26b5707e2ac3|
|壳 3.0 0°|Gemini 305|10.04|68|78.04|64.44, −0.05, 67.19|7978488597e0|

机身重量沿用方案提供的 [Gemini 2 规格](https://www.orbbec.com/products/structured-light-camera/gemini-2/)、[Gemini 305 规格](https://www.orbbec.com/gemini-305/)和 [RealSense D400 系列规格书](https://www.realsenseai.com/wp-content/uploads/2025/09/Intel-RealSense-D400-Series-Datasheet-October-2025.pdf#page=69)。支架按均匀等效密度 1.10 g/cm³ 估算，未加独立紧固件、引线等额外载荷。机身使用均匀长方体外包络，Gemini 2 为 90×25×30、D435i 为 90×25×25、两种小机身为 42×42×23 mm。光学坐标系按前表面中心估算，彩色与深度共用名义位置，不能替代实机传感器间外参和手眼标定。

|支架|装配预览，蓝色为支架|CAD 原点 XYZ，link6 下 mm|定位依据|
|---|---|---|---|
|V1|![V1](../apps/web/public/wrist/gemini2_v1_mount-orbbec_gemini2.png)|0.30, −0.21, 79.85|参考旧装配 (0, −0.21, 79.90)，按当前电机和板面网格修正 X +0.30、Z −0.05 mm|
|宽款|![宽款](../apps/web/public/wrist/d435i_mount-orbbec_gemini2.png)|45.27, 0, 46.82|按 22 mm 孔距、20.4 mm 卡槽和滑块座接触面估算|
|窄款|![窄款](../apps/web/public/wrist/d405_mount_30deg-realsense_d405.png)|51.02, 0, 45.46|同上，按不同的 CAD 原点换算|
|壳 3.0|![壳 3.0](../apps/web/public/wrist/gemini305_case_v3-orbbec_gemini305.png)|66.40, 0, 53.90|沿用壳体相对光学系绕 Z 旋转 180°、后移 25 mm 的关系，按安装槽定位|

四个支架原点 RPY 均为 (0, 0, −90°)。安装角来自 CAD 中的相机接触面，机身旋转在子关节建模。组合张量按各自质心惯量旋转后用平行轴定理平移至组合质心，矩阵单位 kg·m²。每套的 threejs_manifest.json 包含支架来源、原始文件摘要、惯量、模型文件和相机元数据。附加质量已由固定子连杆进入 Pinocchio 模型，避免在重力计算中二次叠加。

## 复现与验证

- 解压模型包时保留目录结构。按 catalog.json 或 README.txt 找到对应文件夹，使用 robot_assembled.urdf 或 model.xml，共享网格位于 meshes。包内网格均用相对路径，在打包前用两个引擎重新加载。
- 数据来自 7 种相机装配 × 3 种夹爪，另加 3 种无腕部相机。每套取 32 个姿态，比对 TCP、光学位姿、重力和六轴刚体惯量矩阵，扣除 MuJoCo 独有的转子等效惯量。24 套的最大位置差 0.00064 mm，旋转差 0.00000212 rad，重力差 0.0000116 N·m，惯量差 0.000000690 kg·m²。关节限位均通过。
- 单侧开度 0、25、50 mm 分别检查 MuJoCo 接触；另对 21 套相机装配做 63 次 Pinocchio/Coal 视觉网格距离检查。检查相机机身与支架相对于腕部、夹爪座、电机、滑块、手指的间隙。固定座最小约 0.051 mm，运动手指与滑块最小约 3.18 mm。未对机身与其自身安装座的卡扣配合、螺钉和线缆做实物公差验证。软件碰撞几何使用支架凸包，可能比实际外形更保守。
- 视觉抓取与动力学标定沿用右侧 340 mm 任务边界。支架网格和机身随运动更新，线缆沿用以机身为中心、各方向 85 mm 半宽的估算包络。手掌追踪、独立手眼标定和 V15 遥控保留原任务范围。
- 工作站旧 320 g 等效负载、手调值和升级前标定备份在本机 backups/pre_mount_v1/。换装前的已保存配置按旧装配编号存放于 rebot_assets/calibrations/assemblies/。不得跨编号套用已辨识参数；触觉传感器未变时保留对应标定状态。
- 用 Hub Python 依次运行 scripts/build_wrist_cad.py、scripts/verify_wrist_catalog.py、scripts/render_wrist_catalog.py、scripts/export_wrist_models.py 可重建资源。第一步需要系统 FreeCAD，仅制作预览需要 Open3D。运行 Hub 不需要下载目录或 CAD 转换工具。

## 测试报告

|离线项目|结果|
|---|---|
|Python 全量回归首轮|268 项中 266 项通过，Gemini 2 软爪与硬爪的 26 姿态 J5 激励跨度不足，分别为 1.959 和 1.926 N·m|
|修复与复测|保留 2.0 N·m 阈值，增加相反方向的 J5、J6 候选姿态。随机采样基座回到中线。软爪和硬爪复测分别为 2.039 和 2.005 N·m。补检预备、目标、离开和返回路径|
|V13.1 静态辨识规划|四款支架分别用 Gemini 2、Gemini 2、D405、Gemini 305 验证，均生成 40 位姿、80 次停靠，基底秩 10，回程及各段通过 340 mm 边界检查|
|专项回归|换装、回滚、参数辨识、动力学、URDF 和安全等组合测试 62 项通过。收尾复测 75 项通过，含上述两个失败用例、独立实时服务、CAN、V14 和 V15。各轮测试有重合，未把复测数加到全量首轮|
|前端|Web 与移动端 TypeScript 检查及生产构建通过。模拟网关的档案、支架预览、网格文件、标定状态接口验证通过|
|真机|没有使能电机、归位或驱动真机。未测实际重量、安装误差、线缆受力或动态制动距离|

### 从离线包加载 Pinocchio 可视和碰撞几何

保留解压后的相对目录。Pinocchio 解析网格时需要将模型目录传入 `package_dirs`。Hub 内部正在使用的模型采用绝对路径。

```python
from pathlib import Path
import pinocchio as pin

path = Path("6ef3290d0bf0/robot_assembled.urdf").resolve()
model = pin.buildModelFromUrdf(str(path))
for kind in (pin.GeometryType.VISUAL, pin.GeometryType.COLLISION):
    geom = pin.buildGeomFromUrdf(model, str(path), kind, package_dirs=[str(path.parent)])
    print(kind, geom.ngeoms)
```
