# DECISIONS

这份文档记录我做 zkbio-rag-demo 过程中的关键技术选型与取舍。

写下来是因为:在面试或 code review 里,"为什么这么做"通常比"做了什么"更值得讨论。
有些选择是 demo 阶段的妥协,生产场景应该重做 —— 这些我也标了出来。

文档里的 📚 框是术语 / 背景知识补充,如果你已经熟悉可以跳过。

更新日期:2026-06-20

---

## 1. 数据 / 业务场景

### 1.1 模式生物选 E. coli(eco)

> 📚 **模式生物 = 科研界默认用的"标准实验对象"。** E. coli(大肠杆菌)在分子生物学
> 和工业生物制造里就是这么一个标杆 —— 文献多、操作成熟、KEGG 通路标注全。
> KEGG 里 E. coli 的代号是 `eco`。

E. coli 在分子生物学和工业生物制造里是公认的标杆菌种 —— 文献量大、操作成熟、KEGG 通路标注完整。
选这个数据集做练手,是因为公开数据丰富、社区学习资源多 —— 不是因为某个特定团队的方向。

### 1.2 三个具体通路:糖酵解 + TCA + 氨基酸代谢

> 📚 **代谢通路 = 一系列化学反应链。** 比如糖酵解就是"葡萄糖→丙酮酸"这条 10 步反应,
> 每一步由一个酶催化。KEGG 把这种反应链画成图,节点是基因/酶/代谢物,边是反应关系。

```
eco00010  Glycolysis / Gluconeogenesis (糖酵解)
eco00020  TCA cycle / Citrate cycle (三羧酸循环)
eco00260  Glycine / Serine / Threonine metabolism (氨基酸代谢)
```

这三个是工业生物制造改造最频繁的通路:
- 糖酵解 / TCA 是碳骨架与能量代谢核心
- 氨基酸代谢直接关联工业氨基酸生产(味精、饲料添加剂等)

后续要扩,加 eco00030(磷酸戊糖)/ eco00270(半胱氨酸)/ eco00400(芳香族氨基酸)
就能覆盖主流工业菌种改造场景。

### 1.3 论文规模 10 篇(demo 阶段)

够验证 pipeline,不够检验真实检索质量。
生产场景至少 100+ 篇起步,典型工业酶方向估计 500-2000 篇就有足够覆盖率。
扩量是个工程问题(分页 + 重试 + 增量入库),不是技术问题。

### 1.4 数据格式选 JSONL 不选 JSON / CSV

> 📚 **JSONL = JSON Lines。** 每行一个完整的 JSON 对象,整个文件不是一个数组。
> 类似日志文件,可以一行一行读不用一次性 load 整个文件。机器学习 / 大模型领域是标配。

- **流式读写**:大文件不用一次性进内存
- **git diff 友好**:每行独立,改一篇论文不会污染整个文件 diff
- **业界标准**:HuggingFace datasets、LangChain document loader 都直接吃 JSONL

CSV 在生物数据里几乎没用 —— 摘要带换行,会让 CSV escape 复杂得没法用。

---

## 2. LLM

### 2.1 GLM-4-Flash(智谱)而不是 GPT / Claude

主要原因有三:
1. **国产化** —— 科研院所采购清单友好,内网部署不受境外 API 限制
2. **永久免费** —— demo 阶段零成本
3. **中文优化** —— 这个 demo 主要场景是中文研究员问中文问题

**Trade-off:** GLM-4-Flash 推理质量 < GLM-4-Plus < GPT-4 / Claude Opus。
对 demo 够用,生产场景应该用 GLM-4-Plus 或开源 Qwen3 自部署。

### 2.2 temperature=0.1,不是默认 0.7

> 📚 **temperature(温度)= LLM 输出随机性的旋钮。**
> 0 = 完全确定性,每次给同样输入产生同样输出。
> 1 = 默认创造性,适合写诗 / 头脑风暴。
> 0.1 = 几乎确定性但留一丝采样空间。
> 类比 iOS:UIView 的 alpha,值越高越"飘"。

实体抽取和回答都需要事实性,creativity 是负担不是 feature。
0.1 不是 0 是因为:全 deterministic 容易卡在某个失败模式上,留一点采样空间让 retry 有可能不同。

### 2.3 max_tokens=600

> 📚 **token = LLM 处理的最小单位。** 大概 1 个 token = 半个英文词 = 1-2 个中文字。
> max_tokens 是回答的"字数上限",超过会被截断。

实测 4-6 句中文回答大约 300-500 token,600 留一倍 headroom。
设太大,LLM 倾向于啰嗦;设太小,回答被截断比幻觉还烦。

---

## 3. Embedding 与检索

> 📚 **embedding(向量化)= 把文本压成一个固定长度的数字向量。**
> bge-small 输出 512 维,每维是一个 float。
> 训练目标:**语义相近的文本,向量空间里距离也近**(余弦相似度高)。
> 这样"查同义词 / 概念相关的句子"就变成"找向量距离近的向量"。
>
> 类比 iOS:类似 Hashable,但保留语义而不是只查相等性。
> 类比 Spotify:推歌不是按歌名匹配,是按"音乐风格向量"找相似。

### 3.1 bge-small-zh-v1.5(100MB)

> 📚 **C-MTEB = 中文文本 embedding 综合 benchmark。** 所有中文 embedding 模型在
> 这里排名,看谁的语义检索准。是中文 embedding 圈的"权威 leaderboard"。
> **bge 系列**是北京智源(BAAI)出的,中文场景常年 SOTA。

| 候选 | 大小 | 中文表现 | demo 适配 |
|---|---|---|---|
| **bge-small-zh-v1.5** | 100MB | C-MTEB 中游 | ✅ 选这个 |
| bge-large-zh-v1.5 | 1.3GB | C-MTEB 强 | demo 杀鸡用牛刀 |
| bge-m3 | 1.3GB | 多语言 SOTA | 生产应该用这个 |
| multilingual-e5-large | 1.2GB | 多语言强 | 第二选择 |

选 small 的判断:**demo 阶段优先验证 pipeline 正确性,不优化 embedding 精度**。
后续如果遇到检索召回质量不够,先换 bge-m3 试,差距应该会很明显。

### 3.2 Chroma 而不是 Milvus / Qdrant / Faiss

> 📚 **向量数据库 = 专门存 embedding 向量、按"距离最近"查的数据库。**
> 跟 MySQL 比:MySQL 按字段精确查(`WHERE name='X'`),向量库按相似度查(最近邻搜索)。
> 索引算法也不一样:MySQL 用 B+ tree,向量库用 HNSW / IVF 这类近似最近邻。
> 用 HNSW 牺牲一点精度,换 10000 倍速度 —— 这是工程常识。

- **Chroma** = 轻量,纯 Python,文件持久化,demo 首选
- **Milvus** = 分布式,生产级,但 demo 杀鸡用牛刀
- **Qdrant** = Rust 写的,性能好,但本地装包略麻烦
- **Faiss** = 算法库,需要自己包装持久化

如果论文规模 < 100 万,Chroma 就够。超过这个量级,直接换 Milvus 不犹豫。

### 3.3 normalize_embeddings=True

> 📚 **normalize = 把向量长度归一化到 1。** 这样算"距离"就等价于算"夹角余弦"。
> bge 系列训练时就是用归一化向量训的,推理时不归一化就跟训练分布不一致,精度掉。

bge 系列训练时用归一化向量算距离,不归一化推理时会拉低精度。
这个参数容易漏,漏了精度损失 5-15%,要看模型卡。

### 3.4 device="mps" (Mac M 系列)

> 📚 **mps = Metal Performance Shaders。** Apple 给 M 系列芯片做的 GPU 加速框架,
> 让 PyTorch 能调用 M 芯片的 GPU 内核。
> 选项:`cpu` / `cuda`(NVIDIA GPU)/ `mps`(Apple Silicon)。

我开发机是 M 系列 Mac,mps 比 cpu 快 3-5 倍。
脚本里写死了,生产环境部署时要参数化。

---

## 4. Chunking(文档切分)

> 📚 **chunk = 切碎的文本片段。** 为什么要切?
> 1. embedding 模型有 token 长度上限(bge-small 是 512 token)
> 2. 长文档整体向量化会"平均掉"局部信息,丢失精度
> 3. LLM context 也有限,塞太长跑不动
>
> 类比 iOS:类似 UITableView 的 cell 复用 —— 把大数据切成可处理的小块。

### 4.1 chunk_size=800 字符,overlap=100

PubMed 摘要平均 1500-2000 字符,800 大致是 1-3 段,能保住语义边界 —— 这是经验值不是定理。

- **太小**(< 400):上下文断裂,"A 导致 B,B 导致 C" 切到 B 之间,LLM 看不懂
- **太大**(> 1500):一个 chunk 混多个主题,向量"平均"掉局部信息,精度下降
- **overlap=100**:相邻 chunk 重叠 100 字符,避免关键句被切两半

注意 800 是字符不是 token —— bge-small 上限 512 token ≈ 800 中文字符 ≈ 1100 英文字符。
PubMed 是英文,理论上 chunk_size 应该按 token 算更准。这是一个 TODO。

### 4.2 用 RecursiveCharacterTextSplitter 不用 SemanticChunker

- **Recursive**:按 separators 顺序尝试(段落 → 行 → 句 → 词),快且可预测
- **SemanticChunker**:按句子 embedding 相似度判语义边界,精度高但慢(每句要 embed 一次)

demo 摘要短,Recursive 足够。
**生产场景如果上 PDF 全文**(几十 KB / 篇),应该换 SemanticChunker。

---

## 5. 检索策略

### 5.1 k=3(Top-3 chunk 进 LLM context)

> 📚 **k 是检索返回的 chunk 数量。** 召回 Top-K 最相似的 chunk,塞进 LLM prompt 当
> 参考材料。k 越大召回越全,但噪音也多,LLM 容易抓不住重点。

- **k 太小**(1-2):召回不够,容易漏关键论文
- **k 太大**(8+):context 变长 + 噪音变多,LLM 抓不住重点(见下方 Lost in the Middle)

> 📚 **Lost in the Middle:** 这是个有名的现象 —— LLM 处理长 context 时,**对中间内容
> 遗忘严重**,前面和后面记得清楚,中间糊。意味着即使你塞 20 个 chunk,中间那 15 个
> 实际利用率很低。这是为什么"塞更多 ≠ 答得更好"的根本原因。

3 是经验起点。**接了 reranker 后**,流程应该改为 retrieve Top-10 → reranker 排序 → Top-3 进 context。
目前没接 reranker,所以直接 Top-3。

### 5.2 不接 BM25 混合检索(已知缺陷)

> 📚 **BM25 = 老牌关键词检索算法,1994 年提出来的。** 它按"词频 + 文档稀有度"打分,
> 强在精确字符串匹配 —— 你搜 "pykF" 它能精准命中,不会扩到 "pykA" 上。
> **混合检索 = BM25 + 向量检索结果融合**,前者管精确,后者管语义,互补。
>
> **RRF(Reciprocal Rank Fusion)= 一种融合方法**,把两个排名按公式合并,不用调权重,
> 鲁棒性好。

纯向量检索对**专有名词 / PMID / 突变位点**这种精确字符串匹配反而弱 —— 同义但写法不一样的会漏。
工业场景里 "pykF" 这种基因名 BM25 命中率反而高。

BM25 + 向量 RRF 融合是工业标配。这是 demo 留的最大债之一,接上去成本不高,但要时间验证。

### 5.3 不接 reranker(已知缺陷)

> 📚 **reranker = 二级精排模型。**
> 第一阶段:向量检索召回 Top-50(快但粗)。
> 第二阶段:reranker 逐对打分重新排序到 Top-3(慢但精)。
>
> **为什么 reranker 比 embedding 精度高?**
> embedding 是把 query 和 doc 各自编码成独立向量,再算距离 —— 两边独立。
> reranker(cross-encoder)是把 query 和 doc **拼一起塞进模型**,模型直接判"这对相关吗",
> 信息利用更充分,精度高一档。代价是必须每对都跑一次 LLM,慢。

BGE-reranker-v2-m3 是 BAAI 自家的,和 embedding 同栈,精度提升明显。
这是 v2 必接的功能。

---

## 6. GraphRAG

### 6.1 为什么做双源(论文 + KEGG)而不是纯 RAG

> 📚 **GraphRAG = Graph-based RAG。** 微软 2024 提出来的方向。
> 跟纯文本 RAG 区别:纯文本 RAG 把文档切碎后向量检索,**只看文本相似度**。
> GraphRAG 把文档/知识抽成图(实体节点 + 关系边),**检索时利用图结构**(邻居、路径)。
>
> 对生物代谢方向是天然契合:代谢通路本来就是图(基因→酶→反应→代谢物),
> 纯文本 RAG 会丢失结构信息。

代谢通路本身是图结构(基因 → 酶 → 反应 → 代谢物),纯文本 RAG 会丢失关系信息。
比如问"提高 pyruvate 产量需要改造哪些酶?",纯文本 RAG 只能在论文里找,
GraphRAG 可以从 KEGG 图谱直接给出 1-hop 邻居的候选酶 —— 这是结构化数据的天然优势。

更重要的是:**代谢网络本身就是图结构** —— 这是 GraphRAG 的天然契合场景,比纯文本 RAG
更能保留实体之间的关系信息(谁催化谁、谁是谁的下游、哪些反应共享 cofactor)。
这是这个 demo 想验证的核心假设之一。

### 6.2 实体抽取上限 5+5+3

> 📚 **实体抽取 = 让 LLM 从问题里识别出关键名词(酶、化合物、通路)。**
> 抽出来之后用这些名词去 KEGG 图谱里匹配节点。
> 上限 5+5+3 是为了限制规模,避免 LLM 一抽抽出几十个噪音实体。

LLM 抽实体时容易自动扩展系列名 —— 给一个 pykA 就列 pykB / pykC 甚至凑 pykZ。
两层防御:
1. **Prompt 里明确禁止**字母枚举 + 强制示例
2. **代码二次裁剪**:即使 LLM 不听话,代码强制截到 5/5/3

> 📚 **guardrail(护栏)= 不依赖模型自觉,在代码层强制规则。**
> "Prompt 里说不要扩展" 是软约束,LLM 偶尔不听。
> "代码里 `list[:5]`" 是硬约束,不管 LLM 给几个,最后都截到 5 个。
> 这是 prompt-only 防御的标准升级路径。

### 6.3 KEGG 节点匹配用 substring,不用 fuzzy match

> 📚 **substring 匹配 = 字符串包含判断。** `"pykF" in "pyruvate kinase F"` → True。
> 简单,但短字符串(如 "g")会过度匹配 —— "g" 几乎在每个 protein name 里都出现。
>
> **fuzzy match = 模糊匹配。** 容忍拼写差异(如 levenshtein 编辑距离 ≤ 2)、
> 发音相近(phonetic)。功能强,但复杂、慢、有时反而误命中(类似名称扯成一团)。

已知缺陷:短名(如 "g")会过度匹配。
**修复思路**:加最小长度阈值(≥ 3 字符)+ word boundary 检查(用正则确保整词匹配)。
这是 Day 2 要做的 bug fix。

### 6.4 1-hop 邻居扩展,上限 25 节点 / context 取 12

> 📚 **1-hop / 2-hop = 图论的"几度邻居"。**
> 1-hop = 直接邻居(我的微信好友)。
> 2-hop = 邻居的邻居(好友的好友)。
> 在 KEGG 里:pykF 的 1-hop 邻居就是和它有直接反应关系的代谢物 / 其它酶。
>
> **hub 节点 = 连接度非常高的节点。** 类比社交网络里的"大 V"。
> 在 KEGG 里,ATP 这种通用辅因子是 hub,几乎和所有反应相关 —— 扩进去会淹没信号。

- **1-hop**:平衡 recall(召回率)和 noise(噪音)。2-hop 会爆炸,3-hop 几乎全图,噪音淹没信号
- **25 节点上限**:防止 hub 节点(高连接度)把 context 撑爆
- **取 12 进 context**:LLM 处理 12 个结构化节点 + 3 篇论文摘要刚好够用

这些数字都是 demo 经验,生产应该按 query 类型自适应。

---

## 7. Prompt 工程

### 7.1 实体抽取 prompt 给两个具体 few-shot

> 📚 **few-shot = 在 prompt 里给 LLM 几个"输入→输出"示例,**LLM 模仿示例的格式回答。
> 类比:类似面试时先看几道例题再做。
> 对 vs **zero-shot**(不给示例,直接问) —— few-shot 通常更稳。

中文问题 + 英文问题各一个,确保 LLM 知道:
- 输出始终用英文学术名(即使输入是中文)
- 不要泛化(给"pyruvate metabolism"不要扩成所有代谢通路)

### 7.2 双引用规则写死在 prompt 里

```
[文献: PMID 42217501]
[通路: KEGG eco00010 - pykF]
```

明确告诉 LLM 不要写 "[基因/化合物名]" 占位符。这种事 LLM 偶尔犯,写一句话就堵住了。
"哪类没有相关结果就不引用哪类" 也很关键 —— 否则 LLM 倾向于硬凑引用。

### 7.3 限制答案 4-6 句中文

设定边界 LLM 反而更聚焦。让它"自由发挥"通常会啰嗦。

---

## 8. 工程基础

### 8.1 Pydantic v2 做数据模型

> 📚 **Pydantic = Python 的数据校验和序列化库。** 类似 Swift 的 `Codable` + 字段约束。
> 你声明 `pmid: str`,运行时如果有人传 int 进来会自动报错。
> JSON 序列化 / 反序列化也是一行 `.model_dump_json()` 搞定。

类型安全,JSON 序列化 / 反序列化自动,字段约束声明式。
比起 dataclass 多写几行,换来运行时校验和清晰的 schema,值。

### 8.2 LangChain LCEL 而不是裸调 SDK

> 📚 **LCEL = LangChain Expression Language。** 用管道符 `|` 串组件:
> ```python
> chain = prompt | llm | parser
> chain.invoke(input)
> ```
> 类比:Combine / RxSwift 的 `.map { ... }.flatMap { ... }` 链式调用。

LCEL 的好处:
- 链路可读
- swap 组件成本低(换模型 / 换 parser 一行改完)
- 自动支持流式 / batch / async

裸调智谱 SDK 短期更简单,长期维护代价高 —— 改一处 API 几十处都要动。

### 8.3 .env + dotenv 管理 secret

> 📚 **12-factor app** 是 Heroku 早年定的 web app 最佳实践,12 条规则。
> 其中一条:**配置(尤其 secret)走环境变量,不进代码仓库**。
> 实现方式:写个 `.env` 文件存 key,代码用 `os.getenv("X")` 读,`.env` 加 .gitignore。

ZHIPUAI_API_KEY 等放 .env,代码读环境变量。
.env 加 .gitignore,.env.example 进仓库 —— 这是 12-factor app 基本规矩。

---

## 9. 如何评估 RAG 答案是否准确

这是 demo 阶段最缺的一块 —— 没有评估就没法说"我改了之后变好了还是变坏了"。

### 9.1 核心难点:RAG 没有"标准答案"

> 📚 **传统 ML 评估**(分类、回归)有明确 label,准确率好算。
> **RAG 评估**没有 ground truth(同一个问题可以有多种好答案),只能用 **相对评估** ——
> 用一组指标来判断答案"是不是基于事实"、"是不是回答了问题"。

所以 RAG 评估的核心思路是:**分两层 + 多指标**。

### 9.2 第一层:检索层指标(retrieved 的 chunk 准不准)

> 📚 **概念准备:**
> - **Top-K 召回**:检索时返回的前 K 个最相关 chunk。
> - **相关(relevant)**:人工标注 / 预设的"应该被检索到的"chunk。
> - 一个问题可以有多个相关 chunk,目标是把它们都召回。

| 指标 | 含义 | iOS 类比 |
|---|---|---|
| **Recall@K** | Top-K 里有多少比例是相关的 | Spotlight 搜索 Top-K 里有几个想要的 |
| **MRR**(Mean Reciprocal Rank) | 第一个相关结果排第几名(取倒数) | 搜索结果里"对的那条"排越靠前越好 |
| **NDCG** | 综合考虑相关性 + 排序质量 | 不光排到了,还要排在前面 |

**Recall@K** 是最直观的:你要的"相关 chunk"集合,Top-K 里出现了几个。
比如 K=3,有 5 个相关 chunk,Top-3 命中了 2 个 → Recall@3 = 2/5 = 40%。

### 9.3 第二层:生成层指标(LLM 给出的最终答案准不准)

> 📚 **RAGAs(Retrieval-Augmented Generation Assessment)= 专门评估 RAG 的开源框架。**
> 用 LLM 当裁判(LLM-as-judge),自动计算下面这几个指标。能跑离线 batch。

| 指标 | 含义(用人话) | 怎么算 |
|---|---|---|
| **Faithfulness**(忠实度) | 答案是不是基于 context,**没胡编** | LLM 检查答案里每句话是不是 context 支持的 |
| **Answer Relevance**(相关性) | 答案是不是**回答了问题** | LLM 检查答案和问题的语义对位 |
| **Context Precision** | 检索回来的 context 里**相关比例**多高 | 噪音 chunk 比例越低越好 |
| **Context Recall** | 应该被检索到的相关 chunk 是不是都到了 | 漏掉关键 chunk 会扣分 |

最关键的是 **Faithfulness**(防幻觉)和 **Answer Relevance**(防答非所问)。
这两个不到 0.8 基本可以判定不能上生产。

### 9.4 实操建议:从 0 搭一个最小评估

```
步骤 1: 手工准备 evaluation set(10-50 个三元组)
  (question, expected_answer, expected_source_pmids)
  来源:
    - 自己读论文摘要,反向出题
    - 让 LLM 从摘要生成 question(注意人工 review,因为 LLM 出题也会幻觉)
    - 注意覆盖"能答的"+"答不出的"(测系统会不会硬编)

步骤 2: 跑评估
  for q in eval_set:
      result = rag_pipeline(q)
      # 记录: retrieved chunks, final answer
  
步骤 3: 自动指标
  - 检索层: Recall@3, MRR  (对比 result.chunks vs expected_source_pmids)
  - 生成层: RAGAs(Faithfulness, Answer Relevance, Context Precision/Recall)

步骤 4: 人工 spot check
  自动指标抓不到的边界情况(语气不对、答得对但啰嗦、引用格式错),
  人工随机抽 10% 复审一遍。
```

### 9.5 LLM-as-judge 的偏见(用的时候要小心)

> 📚 **LLM-as-judge = 用一个 LLM 当裁判,评判另一个 LLM 的输出。** 便宜、批量,
> 但有偏见,要清楚地知道有哪些。

常见三大偏见:
- **Length bias**(长度偏见):偏好长答案,觉得"详细就是好"
- **Position bias**(位置偏见):比较 A vs B 时偏好排第一的
- **Self-preference**(自偏好):偏好和自己输出风格相近的答案

缓解办法:
- **多个 judge 投票**(GPT-4 + Claude + GLM 各评一次,取多数)
- **pairwise 比较代替打分**(让 judge 选 A 好还是 B 好,比"给 8 分"更稳)
- **随机化位置**(A 在前跑一次,B 在前再跑一次,平均)

### 9.6 demo 阶段该做哪一步

最小可执行:
1. **手写 10 个问题**,每个标注期望命中的 PMID(花 1 小时)
2. **写个简单脚本**跑 pipeline,看 Top-3 chunk 是否命中(花 1-2 小时)
3. **目测 final answer**,标注"对 / 部分对 / 错"(花 1 小时)

这一步就能让 demo 从"看起来跑通"升级到"可量化的有数据"。
对面试是巨大的差异化 —— 99% 的候选人 demo 只跑 happy path,不做评估。

接 RAGAs 是 v2 的事(RAGAs 需要 OpenAI 或本地大模型当 judge,demo 阶段有点重)。

---

## 10. 已知缺陷与 v2 路线

按优先级排:

1. **接 BGE-reranker** —— 召回 Top-10 → 精排 Top-3,精度立刻上一个台阶
2. **加离线评估集** —— 见 §9,先手写 10-50 个问答对
3. **修 substring 匹配漏洞** —— §6.3,加最小长度 + word boundary
4. **接 BM25 混合检索** —— EnsembleRetriever + RRF 融合
5. **论文规模扩至 100+** —— fetch_pubmed.py 加 pagination + retry
6. **加 Streamlit 前端** —— 内部研究员可用的最小 UI
7. **加 query rewriting / HyDE** —— 改善抽象问法的检索质量

> 📚 **HyDE(Hypothetical Document Embeddings)** = 不直接用 query 检索,而是让 LLM
> 先编造一个"假设答案",用这个假答案的向量去检索。原因:query 通常短 + 抽象
> ("如何提高产量?"),论文是长 + 具体,假答案和论文风格更接近,向量距离更近。

8. **chunk_size 改按 token 算** —— 当前按字符算,英文场景偏离
9. **加 GitHub Actions CI** —— pytest + lint
10. **常量集中到 config.py** —— model_name / chroma_dir / chunk_size 散落 4 个文件,要重构

这些都是 demo 阶段刻意没做的 trade-off,不是没想到。
