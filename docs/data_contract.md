# 数据清洗与特征表接口规范

本文档用于对齐清洗端 `src/etl/` 与下游建模、看板端 `src/models/`、`src/dashboard/` 之间的数据格式，方便两边并行开发。

## 1. 原始输入

- 文件路径：`淘宝应用上的用户行为数据/tianchi_mobile_recommend_train_user.csv`（项目共享副本使用 Git LFS；本机其他副本可通过 `RAW_USER_CSV` 覆盖）
- 数据规模：12,256,906 行、6 列，约 508 MB，涵盖 10,000 名独立用户
- 时间跨度：`2014-11-18 00` 至 `2014-12-18 23`
- 字段列表：`user_id, item_id, behavior_type, user_geohash, item_category, time`
  - `behavior_type` 取值含义：`1` 为浏览，`2` 为收藏，`3` 为加购，`4` 为购买

附带的 `tianchi_mobile_recommend_train_item.csv` 为原赛题的候选商品子集，本项目面向全站用户分群，不需要关联该表。

## 2. 清洗要求

1. **缺失值处理**：`user_geohash` 缺失率约 68%，属于用户未开启定位的正常现象，不要删除这些行，改为按用户计算定位开启占比 `geohash_ratio`。其余 5 列需核验是否存在缺失。
2. **范围校验**：检查 `behavior_type` 是否均在 `1` 到 `4` 之间、时间是否落在 `2014-11-18 00` 至 `2014-12-18 23`，剔除非法的脏记录并统计条数。
3. **重复值审计**：统计 `user_id`、`item_id`、`behavior_type`、`time` 四列完全一致的记录数量及占比并写入审计报告。由于时间字段仅精确到小时，同一小时内多次浏览同一商品属正常行为，需在报告中明确说明最终是保留还是去重。
4. **极端用户排查**：检查是否存在 31 天内行为量异常极高的疑似刷单或爬虫账号，记录其分布情况，方便建模阶段决定截断或剔除方案。

## 3. 输出文件清单

所有输出文件统一放在 `data/processed/` 下，使用 UTF-8 编码、逗号分隔并包含表头，总大小控制在 2 MB 以内，可直接提交至仓库。

### `cleaning_report.json`

记录清洗前后的关键指标，方便文档组直接写入论文的数据预处理章节。建议包含以下字段：

- `raw_rows`：原始总行数
- `valid_rows`：清洗后保留行数
- `unique_users`、`unique_items`、`unique_categories`：用户、商品、类目去重数
- `missing_counts`：各列缺失数与缺失率
- `exact_duplicate_rows`：完全重复记录数
- `invalid_rows_dropped`：范围异常剔除行数
- `time_min`、`time_max`：时间起止范围

### `daily_stats.csv`

按天汇总的 31 行数据，列名如下：

`date, pv_cnt, fav_cnt, cart_cnt, buy_cnt, total_events, active_uv, buy_uv, pv_to_buy_rate`

- `pv_cnt`、`fav_cnt`、`cart_cnt`、`buy_cnt` 和 `total_events` 是原始行为记录数，保留同一小时内的重复日志。
- `active_uv`、`buy_uv` 和计算 `pv_to_buy_rate` 所用的 `pv_uv` 均按去重用户数统计。
- `pv_to_buy_rate = buy_uv / pv_uv`；当天没有浏览用户时记为 `0.0`。`pv_uv` 用于计算，但不单独写入本表。

### `hourly_stats.csv`

按 0 至 23 点汇总的 24 行数据，列名如下：

`hour, pv_cnt, fav_cnt, cart_cnt, buy_cnt, total_events, active_uv`

- 行为次数按 31 天内对应小时的原始记录累计。
- `active_uv` 是 31 天内在该小时至少有一条行为记录的去重用户数，不是逐日 UV 的累加。

### `funnel_stats.csv`

4 步转化漏斗统计表，列名如下：

`period, step, count, user_cnt, rate_from_pv`

- `count` 是该步骤的行为记录数；`user_cnt` 是在该统计时期发生该步骤的去重用户数。
- `rate_from_pv = user_cnt / pv_user_cnt`，其中 `pv_user_cnt` 是同一时期发生浏览行为的去重用户数；没有浏览用户时记为 `0.0`。
- `cart_or_fav` 的记录数是加购与收藏记录数之和，用户数是加购或收藏用户的并集，不重复计数。
- `period` 取值：`overall` 表示全月，`normal` 表示 12 月 11 日和 12 日以外的所有日期，`d12_preheat` 表示 12 月 11 日，`d12_day` 表示 12 月 12 日当天。
- `step` 取值：`pv`、`cart_or_fav`、`cart`、`fav`、`buy`

由于时间精确到小时，漏斗率描述同一统计时期内的用户行为共现，不表示可验证的逐事件先后顺序或因果关系。

### `user_features.csv`

核心用户特征宽表，共 10,000 行，每行对应一名独立用户。

| 维度 | 列名 | 类型 | 口径说明 |
| :--- | :--- | :--- | :--- |
| 主键 | `user_id` | int/str | 用户唯一标识，不可重复 |
| 活跃粘性 | `total_events` | int | 31 天总行为次数 |
| 活跃粘性 | `active_days` | int | 产生行为的天数，范围 1 到 31 |
| 活跃粘性 | `avg_daily_events` | float | `total_events / active_days` |
| 活跃粘性 | `recency_active` | int | 最近活跃日期距 `2014-12-18` 的天数，范围 0 到 30 |
| 行为复购 | `pv_cnt` | int | 浏览次数 |
| 行为复购 | `fav_cnt` | int | 收藏次数 |
| 行为复购 | `cart_cnt` | int | 加购次数 |
| 行为复购 | `buy_cnt` | int | 购买次数 |
| 行为复购 | `buy_days` | int | 产生购买的天数，范围 0 到 31 |
| 行为复购 | `has_buy` | int | 是否成交，有购买为 `1`，无购买为 `0` |
| 行为复购 | `recency_buy` | int | 最近购买日期距 `2014-12-18` 的天数，无购买填 `32` |
| 转化效率 | `pv_to_buy_rate` | float | `buy_cnt / (pv_cnt + 1)` |
| 转化效率 | `cart_fav_ratio` | float | `(cart_cnt + fav_cnt) / total_events` |
| 转化效率 | `intent_to_buy_rate` | float | `buy_cnt / (cart_cnt + fav_cnt + 1)` |
| 品类探索 | `unique_items` | int | 交互过的去重商品数 |
| 品类探索 | `unique_categories` | int | 交互过的去重类目数 |
| 品类探索 | `buy_categories` | int | 购买过的去重类目数 |
| 品类探索 | `top1_cat_ratio` | float | 交互最多单类目的行为数占 `total_events` 的比例 |
| 作息大促 | `night_ratio` | float | 22:00 至次日 02:59 行为数占 `total_events` 的比例 |
| 作息大促 | `weekend_ratio` | float | 周六与周日行为数占 `total_events` 的比例 |
| 作息大促 | `d12_event_ratio` | float | 12 月 11 日与 12 日两天行为数占 `total_events` 的比例 |
| 作息大促 | `d12_buy_ratio` | float | 12 月 12 日购买数占 `buy_cnt` 的比例，无购买填 `0.0` |
| 定位习惯 | `geohash_ratio` | float | `user_geohash` 非空记录数占 `total_events` 的比例 |

其中 `pv_to_buy_rate = buy_cnt / (pv_cnt + 1)` 和 `intent_to_buy_rate = buy_cnt / (cart_cnt + fav_cnt + 1)` 是带平滑项的行为次数比值，不是概率，可能大于 1；其余占比字段按对应事件数除以 `total_events` 或 `buy_cnt` 计算，分母为 0 时填 `0.0`。

## 4. 脚本与提交说明

清洗脚本放在 `src/etl/` 下，建议按执行顺序命名为 `01_audit_clean.py`、`02_build_macro_stats.py` 和 `03_build_user_features.py`。原始 CSV 在项目根目录的 `淘宝应用上的用户行为数据/` 中通过 Git LFS 跟踪；其他本机原始数据和临时文件不要加入 Git。提交前请用 `git status` 检查暂存内容。
