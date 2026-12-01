# 盲测评分页

主计划 M1 的评分工具：同一张照片的两个版本左右随机排列，你选更喜欢的一边。结果用于第 5 节的偏好验收规则。

## 文件

| 文件 | 作用 |
|---|---|
| `index.html`、`rating.js`、`rating.css` | 评分页本身，纯静态，不联网，不需要服务器 |
| `build_rating_bundle.py` | 把两组版本图片做成一个对比包 |
| `analyze_ratings.py` | 把导出的评分和答案对照，按规则给出结论 |

测试在 `tests/test_rating_tool.py`。

## 用法

1. 准备 `pairs.json`，列出每张照片的 A、B 两个版本（同尺寸），并写明哪个是基线、哪个是候选。格式见 `build_rating_bundle.py` 开头的说明。
2. 生成对比包（输出目录必须是新的）：

   ```bash
   venv/bin/python -I frontend/rating/build_rating_bundle.py pairs.json data/m1_photos/rating/<名字>
   ```

3. 用浏览器打开 `data/m1_photos/rating/<名字>/index.html`，直接双击即可。按 `1` 选左边更好，`2` 选差不多，`3` 选右边更好；`←`、`→` 翻页。点图片可以放大，放大后按空格键切换左右。
4. 评完点"导出结果"，保存下载的 `ratings-*.json`。
5. 对照答案：

   ```bash
   venv/bin/python -I frontend/rating/analyze_ratings.py data/m1_photos/rating/<名字>.key.json ratings-xxx.json
   ```

## 怎么保证"盲"

- 页面只知道"左"和"右"。哪个版本在哪边，只写在对比包旁边的 `<名字>.key.json` 里，页面不会读取它。评分前不要打开这个文件。
- 左右按固定种子随机，而且两边各占一半（单数时差一张），照片顺序也打乱。
- 两个版本用完全相同的方式缩小（长边默认 2048 像素）并保存为同样质量的 JPEG。
- 页面背景是中性灰，避免影响对颜色的判断。

## 注意

- 评分实时保存在当前浏览器里。换浏览器、用无痕窗口或清除网站数据都会丢失，请及时导出。
- 结论规则：至少 30 张、全部评完；非平局里候选胜出的单侧二项检验 p ≤ 0.05；候选被标"明显变差"不超过 2 张。少于 30 张时只报告结果，结论记为 `not_a_formal_test`。
