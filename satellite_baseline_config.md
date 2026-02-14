# 卫星/星座与仿真数据集：基本设定参考（基于 STK_simulation.ipynb 与 corpus_generate.ipynb）

> 生成日期：2026-01-23

本文档从以下两份 notebook 中提取“明确写死/可直接推断”的关键设定，用于后续实验复现与对齐：

- `STK_simulation.ipynb`：STK 场景中的轨道/星座/传感器/访问约束等
- `corpus_generate.ipynb`：语料生成时使用的抽象物理与约束参数（用于文本生成/判定逻辑）

---

## 1. STK 场景中的卫星与星座设定（来自 `STK_simulation.ipynb`）

### 1.1 种子卫星（Seed Satellite）

- 对象：`Satellite/COL`（种子星）
- 轨道传播器：`J4`（`SetPropagatorType(2)`）

#### 经典轨道要素/参数（近圆轨道）

| 参数 | 取值 | 备注 |
| --- | ---: | --- |
| 近地点高度 | 600 km | `PerigeeAltitude.Value = 600` |
| 远地点高度 | 600 km | `ApogeeAltitude.Value = 600` |
| 倾角 | 75 deg | `Inclination.Value = 75` |
| 近地点幅角 | 0 deg | `ArgOfPerigee.Value = 0` |
| 升交点赤经/节点经度 | 0 deg | `AscNode.Value = 0` |
| 位置类型 | True Anomaly | `LocationType = eLocationTrueAnomaly` |
| 真近点角 | 0 deg | `Location.Value = 0` |

> 结论：600 km 圆轨道、75° 倾角的 LEO 种子星。

### 1.2 Walker 星座

- 星座生成命令：Walker（Delta）

| 参数 | 取值 |
| --- | ---: |
| 类型 | Delta |
| 轨道面数 | 10 |
| 每轨道面卫星数 | 3 |
| 面间相位增量 | 1 |
| 总卫星数 | 30 |

> 注：代码中随后将 CoverageDefinition 的 `AvailableAssets` 迭代加入 `Constellation 'COL'`，其中可能包含卫星/传感器等资产，具体资产列表依赖 STK 的对象与返回顺序。

---

## 2. STK 场景中的传感器与访问约束（来自 `STK_simulation.ipynb`）

### 2.1 传感器（载荷）

- 传感器对象：`Sensor/Cam`（挂载在种子星下）
- 视场：Simple Conic

| 参数 | 取值 | 备注 |
| --- | ---: | --- |
| 半张角 | 30 deg | 代码注释提到 40°，但实际调用为 `SetPatternSimpleConic(30, 1)` |
| 形状参数 2 | 1 | `SetPatternSimpleConic(halfAngle, resolution)` 的第二参数 |

### 2.2 Access 约束：Range

| 参数 | 取值 | 备注 |
| --- | ---: | --- |
| 启用 Max Range | True |  |
| 最大距离 | 1100 | STK Range constraint 单位通常为 km（以场景单位为准） |

### 2.3 目标/可见性约束（Target side constraints）

| 约束 | 取值 | 备注 |
| --- | ---: | --- |
| 最小仰角（Min Elevation） | 25 deg | 目标侧约束 |
| 光照条件 | DirectSun | 只允许直射太阳条件 |

---

## 3. STK 覆盖分析相关设定（来自 `STK_simulation.ipynb`）

> 这部分不属于“卫星本体参数”，但会直接影响覆盖/可访问窗口与后续指标。

- CoverageDefinition：`CovDef`，并创建序列 `CovDef0..CovDef300`（每 10 km 一档）
- BoundsType：LatLon Region（值 6）
- Grid 分辨率：`Grid.Resolution.LatLon = 6`
- 覆盖点高度：
  - `CovDef`：Altitude = 10 km
  - `CovDef0..300`：Altitude = 0..300 km（步长 10）

---

## 4. 语料生成中的抽象物理/约束参数（来自 `corpus_generate.ipynb`）

> 说明：以下参数用于“数据生成/判定逻辑/文本解释”，并非 STK 的真实物理模型。

### 4.1 姿态机动（Slew）

- 最大机动速率：`MAX_SLEW_RATE = 1.0 deg/s`
- 距离/角度估算：使用经纬度差的粗略距离，并将“距离 → 需要机动角度/时间”进行简化估计。

### 4.2 电量状态（SOC）与功耗模型

- SOC 初值：随机采样（常见区间 20~90；强制成功样本 60~90）
- 任务功耗率（%/sec）示例（`calculate_physics_impact`）：

| 任务类型 | 功耗率（%/sec） |
| --- | ---: |
| IMAGING | 0.15 |
| DOWNLOAD | 0.10 |
| BATCH_IMAGING | 0.20 |

> 注：代码中还存在 `PhysicsEngine.predict_soc()` 的另一套参数（如 0.12/0.15），以主生成链路实际调用为准。

### 4.3 阴影（Eclipse/Umbra）约束

- 基于 `eclipse_dataset.csv` 中的 Umbra 时间段
- 逻辑：若任务时间窗与 Umbra 区间有交集，则判定供电风险（可能失败/不可行）

---

## 5. 快速复现清单（用于对齐实验条件）

- STK 轨道：600 km 圆轨道，倾角 75°，J4 传播
- 星座：Walker Delta，10×3=30 星
- 载荷：Simple Conic，半张角 30°，Max Range 1100 km
- 访问约束：Target Min Elevation 25°；Lighting DirectSun
- 语料抽象约束：MAX_SLEW_RATE 1 deg/s；SOC/功耗为规则模型；Umbra 交集判定

---

## 6. 备注与待确认项

1. Range constraint 的单位与场景单位设置相关（通常为 km），若需严格对齐请在 STK 场景中确认单位配置。
2. `AvailableAssets` 的对象顺序与包含类型可能随 STK 场景对象有所变化，若后续要严格区分“卫星/传感器”，建议显式筛选对象类型而非按 index 奇偶。
