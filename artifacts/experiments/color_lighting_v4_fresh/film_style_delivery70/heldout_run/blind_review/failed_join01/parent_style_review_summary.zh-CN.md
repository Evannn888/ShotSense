# 70% held-out review: joined descriptive record

父级在A–E标签遮蔽状态下查看24张对照图，完成并封存评审后才关联真实列名。源照片此前已被查看，且不同look可能容易辨认，因此这是小样本主观复核，不是独立盲测或统计显著性试验。

单一偏好（排除并列）：original 0例；current_default 1例；warm_film 2例；clean_film 0例；teal_orange 3例。
并列选择：18例，路线在并列中出现次数单独记录为 original 7次；current_default 2次；warm_film 7次；clean_film 14次；teal_orange 14次；这些次数不算胜场。
灰阶/黑白控制：3例（portrait_skin-04、backlight_highcontrast-38908629、night_dimintent-39040880），作为控制样本保留，不作为彩色look的胜出证据。

评审意见显示风格偏好依赖照片意图：暖色夕阳和已经成片的逆光照片往往不需要进一步“纠正”；青橙分离在部分夜景或混合光照片中更有电影感，但另一些场景里提高暗部会产生灰雾感、减弱黑位。风暴海景和阴天景中，偏暖改变了云层/水面的既有色感，冷色或原图则可能更协调。这里记录的是审阅者对风格取舍的描述，不是恢复真实光线的证据。

具体例子：
- `backlight_highcontrast-14805837`：偏好 original, clean_film；可接受 teal_orange, warm_film。A/C保留柔和金色逆光和剪影，原片已像成片；D青暗阴影更戏剧化，可作另一风格。B偏黄褐使雾气和暗人像更混浊，不首选这种继续加暖。并无证据能恢复本就被遮蔽的脸部。
- `indoor_mixedlight-18243139`：偏好 teal_orange；可接受 original, warm_film, clean_film。B暖窗光与青色阴影分离明确，有电影氛围；C/D原有暖暗氛围亦成立。A暗部泛灰且颗粒更显眼，此图不宜再提暗部。E偏蓝冷暗，作为较冷风格可接受但不首选。
- `landscape_flatlight-34958220`：偏好 teal_orange；可接受 original, warm_film, clean_film。E冷山地与微暖云光较协调，D偏清冷亦成立；A已有成熟戏剧云层，B暖复古可选但改变天气色感。C前景黄绿更显，整体更像叠加HDR与饱和，不首选。原图本已调色，不能把更重视作普遍提升。

逐张首选、可接受、回避、原片评审分类、备注和信心见 `parent_joined_review.csv` 与 `parent_joined_review.json`。图库含原图、current default、三个70%源起风格，以及来源归属、原片评审标记、原生像素裁切和工程总览。
