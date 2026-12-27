// School books are also opened from disk. No fetch, shared origin or external fonts required.
;(() => {
  const main = document.querySelector('main')
  if (!main || location.pathname.endsWith('/print.html')) return
  const zh = document.documentElement.lang.startsWith('zh')
  const t = (cn, en) => zh ? cn : en

  function element(tag, cls, text) {
    const el = document.createElement(tag)
    if (cls) el.className = cls
    if (text != null) el.textContent = text
    return el
  }
  function button(text, handler) {
    const el = element('button', '', text)
    el.type = 'button'
    el.addEventListener('click', handler)
    return el
  }
  function group(label, items, onPick, cls = 'fg-options') {
    const list = element('div', cls)
    list.setAttribute('role', 'group')
    list.setAttribute('aria-label', label)
    items.forEach((name, i) => list.append(button(name, () => onPick(i))))
    return list
  }
  function select(list, index) {
    Array.from(list.children).forEach((el, i) => el.setAttribute('aria-pressed', String(i === index)))
  }
  function feedback() {
    const out = element('div', 'fg-output')
    out.setAttribute('role', 'status')
    out.setAttribute('aria-atomic', 'true')
    return out
  }
  // Use the same component for a static reading diagram and a live experiment.
  function render(parent, name, draw, interactive = false) {
    const fig = element('figure', 'reading-figure')
    const caption = element('figcaption', '', name)
    // Keep the full drawing on the page. On narrow screens start with the
    // reflowed steps, where labels are large enough to read without zooming.
    const compact = interactive || parent.getBoundingClientRect().width < 600
    const content = element('div', 'fg-content')
    draw(content)
    const original = element('details', 'fg-source')
    const summary = element('summary', '', compact ? t('查看原图', 'View original diagram') : name)
    original.append(summary)
    parent.before(fig)
    if (compact) {
      original.append(parent)
      fig.append(caption, content, original)
    } else {
      fig.classList.add('fg-overview')
      original.append(content)
      fig.append(parent, original)
    }
  }

  function guide(fig, kind, stages) {
    const list = element(kind === 'path' ? 'ol' : 'ul', 'fg-' + kind)
    for (const stage of stages) {
      const [heading, detail] = stage.split('~')
      const item = element('li')
      item.append(element('strong', '', heading))
      if (detail) item.append(element('span', '', detail))
      list.append(item)
    }
    fig.append(list)
  }
  const experiments = new Map()
  experiments.set('item-context-pairs', [t('从一次阅读里能得到多少对样本？', 'How many pairs can one visit produce?'), fig => {
    const ids = ['A','B','C','D','E']
    let center = 2, radius = 1
    const modes = group(t('配对规则','Pairing rule'), [t('半径 1','Radius 1'), t('半径 2','Radius 2'), t('整篮配对','Basket')], i => {
      radius = [1,2,4][i]
      update()
    })
    const row = group(t('选择中心文章','Choose a centre'), ids, i => { center = i; update() }, 'fg-items')
    const pairs = feedback()
    const bar = element('div','fg-visit')
    const total = element('div','fg-total')
    const help = element('div','fg-help',t('点一篇文章作中心。绿色标出能与它配对的文章。','Select a centre. Green marks the articles it can pair with.'))
    fig.append(modes,help,row,pairs,bar,total)
    function update() {
      const count = ids.map((_,i) => Math.min(i,radius) + Math.min(4-i,radius))
      const neighbors = ids.filter((_,i) => i !== center && Math.abs(i-center) <= radius)
      const sum = count.reduce((a,b) => a+b,0)
      select(modes,[1,2,4].indexOf(radius))
      select(row,center)
      bar.replaceChildren()
      ids.forEach((id,i) => {
        row.children[i].classList.toggle('neighbor',neighbors.includes(id))
        const col = element('div',i === center ? 'chosen' : '')
        col.append(element('span','',id),element('strong','',count[i]))
        bar.append(col)
      })
      pairs.textContent = neighbors.map(id => '(' + ids[center] + ', ' + id + ')').join('   ')
      total.textContent = t('五个位置合计 ','All five positions · ') + count.join(' + ') + ' = ' + sum + t(' 对',' pairs')
      pairs.append(element('span','fg-sr',total.textContent))
    }
    update()
  }])
  experiments.set('part2-i2i-word2vec', [t('交换 B 和 E，再看 C 的邻居','Swap B and E. Which neighbours change?'), fig => {
    let swap = false
    const pick = group(t('点击顺序','Click order'),[t('原顺序','Original'),t('交换 B 和 E','Swap B and E')], i => {swap = !!i; update()})
    const sequence = element('div','fg-items')
    const result = feedback()
    fig.append(pick,sequence,result)
    function update() {
      const ids = swap ? 'AECDB' : 'ABCDE'
      select(pick, Number(swap))
      sequence.replaceChildren(...Array.from(ids,(id,i) => element('span',i===2?'center':i===1||i===3?'neighbor':'',id)))
      result.replaceChildren()
      for (const [name,values] of [[t('半径 1','Radius 1'), ids[1]+' · D'],[t('整篮配对','Basket'),'A · B · D · E']]) {
        const line = element('div','fg-row')
        line.append(element('strong','',name),element('span','',values))
        result.append(line)
      }
    }
    update()
  }])
  experiments.set('part2-i2i-eges', [t('同一篇文章，作者占多少权重？','How much weight goes to the author?'), fig => {
    const names = ['ID',t('作者','Author'),t('类别','Category')]
    const values = [[1,3,2],[1,1,1],[0,1,1]]
    const labels = [t('已学习','Learned'),t('等权','Equal'),t('新文章','New item')]
    const choices = group(t('合并方式','Combination'),labels,update)
    const weights = element('div','fg-weights')
    const out = feedback()
    fig.append(choices,weights,out)
    function update(i) {
      const sum = values[i].reduce((a,b) => a+b,0)
      select(choices,i)
      weights.replaceChildren()
      values[i].forEach((v,j) => {
        const row = element('div','fg-weight')
        const track = element('span')
        const fill = element('i')
        fill.style.width = 100*v/sum + '%'
        track.append(fill)
        row.append(element('span','',names[j]),track,element('strong','',v === 0 ? '—' : v+' / '+sum))
        weights.append(row)
      })
      out.textContent = [
        t('作者占 3/6。若只有作者的第一维是 1，其余为 0，结果就是 0.5。','The author receives 3/6. If only the author has a 1 in the first coordinate and the others have 0, the result is 0.5.'),
        t('三个来源各占 1/3。用同一组坐标，第一维变成了 1/3。','Each source contributes 1/3. The same coordinates now give 1/3.'),
        t('新 ID 还没有向量。这里假设作者和类别都已见过，各取一半。','The ID has no vector yet. Here the author and category are known, so each contributes half.')
      ][i]
    }
    update(0)
  }])
  experiments.set('part2-i2i-airbnb', [t('一次预订，多了哪些训练对？','Which pairs does a booking add?'), fig => {
    const pick = group(t('会话结果','Outcome'), [t('预订 B','Booked B'),t('只浏览','Views only')],update)
    const views = element('div','fg-stays')
    const out = feedback()
    fig.append(pick,views,out)
    function update(i) {
      select(pick,i)
      views.replaceChildren()
      for (const listing of ['L₁','L₂','L₃']) {
        const step = element('div')
        step.append(element('strong','',listing))
        if (!i) step.append(element('span','','↓'),element('span','', '('+listing+', B)'))
        views.append(step)
      }
      out.textContent = i ? t('仍可训练相邻浏览对。没有预订，额外配对为 0。','Adjacent views still supply local pairs. Without a booking there are no extra pairs.') :
        t('额外得到 3 对。即使 L₁ 和 B 相隔很远，也能配在一起。','Three extra pairs. Even L₁, far from B in the visit, pairs with B.')
    }
    update(0)
  }])
  experiments.set('book-shelf-selection', [t('两个位置，选哪两篇？','Two spaces on the shelf'), fig => {
    const pool = [
      ['A', t('树的遍历','Tree traversal'), 92],
      ['B', t('树的遍历','Tree traversal'), 90],
      ['C', t('图搜索','Graph search'), 84],
      ['D', t('栈','Stacks'), 73]
    ]
    const pick = group(t('选择规则','Selection rule'), [t('按分数选','Highest scores'), t('覆盖两个主题','Two topics')], update)
    const chart = element('div','fg-books')
    const answer = feedback()
    fig.append(pick,chart,answer)
    for (const [id,topic,score] of pool) {
      const row = element('div','fg-book')
      const track = element('span')
      const fill = element('i')
      fill.style.width = score + '%'
      track.append(fill)
      row.append(element('strong','',id),element('span','',topic),track,element('strong','',score))
      chart.append(row)
    }
    function update(i) {
      select(pick,i)
      const first = pool[0]
      const second = pool.find((p,j) => j > 0 && (!i || p[1] !== first[1]))
      pool.forEach((item,j) => chart.children[j].classList.toggle('chosen',item === first || item === second))
      const total = first[2] + second[2]
      const choice = element('strong','',first[0] + ' + ' + second[0] + ' = ' + total + t(' 分',' points'))
      answer.replaceChildren(choice, element('span','', i ?
        t('B 和 A 都讲树。换成 C，少 6 分，多一个主题。','B also covers trees. Replacing it with C costs six points and adds a topic.') :
        t('A 和 B 得分最高，两篇都讲树。','A and B have the highest scores. Both cover trees.')))
    }
    update(0)
  }])

  experiments.set('part4-dpp-determinant', [t('两条单位向量围出的面积','Area spanned by two unit vectors'), fig => {
    const label = element('label','fg-similarity')
    const control = element('input')
    control.type = 'range'
    control.min = -1
    control.max = 1
    control.step = 0.1
    control.value = 0.9
    const readout = element('strong')
    label.append(element('span','',t('余弦相似度 r','Cosine similarity r')),control,readout)
    const plot = element('div','fg-area')
    const out = feedback()
    const sketch = element('div','fg-parallelogram')
    const shape = element('div')
    const base = element('span')
    const side = element('span')
    sketch.append(shape,base,side)
    sketch.setAttribute('aria-hidden','true')
    plot.append(sketch,out)
    const hint = element('div','fg-help',t('拖动滑块，比较 0.9 和 0.1。两条边长度都是 1，夹角变了，面积也随之改变。','Compare 0.9 with 0.1. Both edges have length 1. The area changes with the angle.'))
    fig.append(label,plot,hint)
    function update() {
      const r = control.valueAsNumber
      const det = 1 - r * r
      const height = Math.sqrt(det)
      readout.textContent = r.toFixed(1)
      sketch.style.setProperty('--shift', (1-r)*50 + '%')
      shape.style.transform = 'matrix(1,0,'+(-r)+','+height+',0,0)'
      side.style.transform = 'rotate('+(-Math.acos(r))+'rad)'
      out.replaceChildren(
        element('span','', t('面积 ≈ ','Area ≈ ') + height.toFixed(3)),
        element('strong','','det(S) = 1 − r² = '+det.toFixed(2)),
        element('span','', det === 0 ? t('两条向量共线，面积为零。','Collinear vectors span zero area.') :
          r === 0 ? t('两条向量垂直，面积最大。','Perpendicular vectors give the largest area.') :
          t('行列式等于面积的平方。','The determinant equals the squared area.'))
      )
    }
    control.addEventListener('input',update)
    update()
  }])

  experiments.set('part6-2-causal-mask', [t('预测下一个词时能看到哪些位置？','Which positions can predict the next token?'), fig => {
    const tokens = ['A','B','C','D']
    const hint = element('div','fg-help',t('选一行查看。0 表示允许注意，−∞ 表示屏蔽。','Select a row. A 0 allows attention and −∞ blocks it.'))
    const grid = element('div','fg-mask')
    const rows = group(t('当前位置','Current position'),tokens,update,'fg-queries')
    grid.append(element('span'),...tokens.map(id => element('strong','',id)),rows)
    tokens.forEach((_,i) => tokens.forEach((_,j) => grid.append(element('span',j<=i?'allowed':'',j<=i?'0':'−∞'))))
    const out = feedback()
    fig.append(hint,grid,out)
    function update(i) {
      select(rows,i)
      Array.from(grid.children).slice(6).forEach((cell,k) => cell.classList.toggle('active',Math.floor(k/4) === i))
      const seen = tokens.slice(0,i+1).join(' · ')
      const next = tokens[i+1] || 'E'
      out.textContent = t('在 '+tokens[i]+' 处，只能看到 '+seen+'，用它们预测 '+next+'。','At '+tokens[i]+', the model sees '+seen+' and predicts '+next+'.')
    }
    update(1)
  }])

  // Each stage pairs a short label with its explanation.
  const plates = {
    "co-saves": ["pair", "同样有两位共同读者|A 与 B~2 ÷ √24 ≈ 0.41|A 与 C~2 ÷ √8 ≈ 0.71|差别~分子相同，第二组的分母更小", "Two readers in common in both cases|A and B~2 ÷ √24 ≈ 0.41|A and C~2 ÷ √8 ≈ 0.71|Difference~Same numerator, smaller denominator in the second pair"],
    "fpsa-exposure": ["pair", "100 人浏览，第二件有多少人看见？|先 A 后 B~100 × 80% = 80 人看见 B|先 B 后 A~100 × 25% = 25 人看见 A|再看第三件~两种顺序都剩 20 人", "Who sees the second item out of 100 visitors?|A then B~100 × 80% = 80 see B|B then A~100 × 25% = 25 see A|Third position~20 visitors reach it in either order"],
    "learning-targets": ["pair", "三种训练材料|续写~A、B、C 之后出现了 D|示范~给想学树的读者推荐树的遍历|偏好~同一个问题，读者更喜欢 D 而非 E", "Three ways to supply a target|Continuation~D follows A, B, C|Demonstration~Recommend tree traversal to someone learning trees|Preference~For the same request a reader prefers D to E"],
    "mmr-third-pick": ["pair", "多选一篇 B，下一名就变了|只选了 A~D 得 0.530，高于 E 的 0.435|又选了 B~D 降至 0.350，E 为 0.405|原因~D 和 B 更像，重复惩罚更大", "Adding B changes the next pick|After A~D scores 0.530, ahead of E at 0.435|After A and B~D falls to 0.350, behind E at 0.405|Reason~D resembles B more and takes a larger penalty"],
    "part1-ability-map": ["path", "从已有行为到推荐理由|记忆~曾经一起出现|泛化~新组合也能打分|语义~用内容理解兴趣|推理~联系多个偏好", "From past behaviour to a reason|Memory~Observed together|Generalisation~Score a new combination|Semantics~Use content to infer interests|Reasoning~Connect several preferences"],
    "part1-e2e-generative": ["path", "给下一段序列一个开头|上下文~阅读记录和当前场景|解码~根据已有前缀预测下一项|推荐结果~将生成的标识映射回物品", "Completing a sequence|Context~Recent items and situation|Decode~Predict the next part given the prefix|Resolve~Map generated IDs to items"],
    "part1-ecosystem": ["pair", "推荐一次，谁会受影响？|读者~哪些内容值得继续读？|创作者~作品能否到达合适的读者？|平台~今天的分配会怎样影响明天的供给？", "Three perspectives on a recommendation|Reader~What is worth reading next?|Creator~Does the work reach the right audience?|Platform~How will today's choices affect future supply?"],
    "part1-feature-sign-layout": ["pair", "一种 64 位特征编码|高 32 位~字段编号，区分城市和商品等不同类型|低 32 位~该字段下的取值编码", "One 64-bit feature key|High 32 bits~Field identifier, such as city or item|Low 32 bits~Value encoded within that field"],
    "part1-feature-to-embedding-pipeline": ["path", "商品编号怎样进入模型|原始值~商品 10001|编码~字段编号与取值组成键|查表~取出该键对应的向量", "How an item ID enters the model|Record~Item 10001|Key~Encode the field and its value|Lookup~Read the vector for this key"],
    "part1-recommendation-pipeline": ["path", "首页片单怎样缩短|召回~从片库找候选|排序~按预测分数排列|重排~检查重复与展示限制", "From a catalogue to a shelf|Retrieve~Find plausible titles|Rank~Sort by predicted score|Rerank~Check repetition and display rules"],
    "part1-score-function": ["path", "给一个候选打分|输入~用户 U、物品 I、场景 C|计算~f(U, I, C)|比较~同一请求下候选的分数", "Scoring a candidate|Inputs~User U, item I, context C|Compute~f(U, I, C)|Compare~Scores within this request"],
    "part1-sparse-dense-encoding": ["pair", "同一个接口，两种信息|离散字段~用键区分类别，例如城市编号|连续字段~保留数值大小，例如预测点击率", "Two kinds of information|Categorical~Use a key to name a category such as a city|Continuous~Preserve a magnitude such as predicted click rate"],
    "part1-time-snapshot": ["pair", "在 12:30 截断记录|当时可用~A、D 的评分是 3 和 5，均分为 4|未来信息~12:35 才给 B 打的 1 分不能回填", "Freeze the history at 12:30|Available~A and D have ratings 3 and 5, averaging 4|Future~The rating of 1 for B at 12:35 must stay out"],
    "part2-cf-itemcf": ["path", "从一件衣服找到另一件|种子~用户喜欢 T 恤|共现~许多人还喜欢夹克|候选~检查是否推荐夹克", "Starting with one item|Seed~A reader likes a T-shirt|Overlap~Others also liked a jacket|Candidate~Consider that jacket"],
    "part2-cf-mf": ["path", "用三个分量手算一次内积|用户~(0.8, 0.2, −0.3)|物品~(0.6, 0.4, 0.1)|预测分~0.48 + 0.08 − 0.03 = 0.53", "A three-coordinate dot product|User~(0.8, 0.2, −0.3)|Item~(0.6, 0.4, 0.1)|Score~0.48 + 0.08 − 0.03 = 0.53"],
    "part2-cf-swing": ["pair", "每个用户对只计一次|h 与 p~AB、AC、BC 贡献 1/5 + 1/3 + 1/3 = 13/15|h 与 t~只有 AB 贡献 1/5", "Count each user pair once|h and p~AB, AC, BC contribute 1/5 + 1/3 + 1/3 = 13/15|h and t~Only AB contributes 1/5"],
    "part2-cf-usercf": ["pair", "邻居带来的候选|相似度 0.85~第一位邻居喜欢夹克|相似度 0.70~第二位邻居喜欢卫衣", "Candidates from neighbours|Similarity 0.85~The first neighbour likes a jacket|Similarity 0.70~The second likes a hoodie"],
    "part2-sequence-mind": ["path", "一个人可以有多种兴趣|输入~书、鞋、键盘、跑步机|路由~把相关行为分配给兴趣向量|检索~不同兴趣各找一组候选", "One reader, several interests|Input~Books, shoes, keyboard, treadmill|Routing~Assign related events to interest vectors|Retrieval~Search for each interest"],
    "part2-sequence-sdm": ["pair", "当前会话与长期兴趣|短期~刚才连续看了什么？|长期~过去持续关注什么？|门控~决定两种表示怎样组合", "Recent and lasting interests|Short term~What happened in this visit?|Long term~What recurs over time?|Gate~Combine the two representations"],
    "part2-streaming-trinity": ["path", "历史记录如何变成检索入口|聚类~组织相似的物品|统计~记录各个簇被访问的频率|召回~从感兴趣的簇中找候选", "From visits to a search index|Cluster~Group similar items|Count~Track visits per cluster|Retrieve~Look inside clusters of interest"],
    "part2-streaming-vq": ["path", "流式更新量化索引|编码~计算物品向量|分配~找到接近的码字|更新~用移动平均调整中心", "Updating a quantised index|Encode~Compute an item vector|Assign~Find a nearby codeword|Update~Adjust centroids with moving averages"],
    "part2-two-tower-architecture": ["pair", "两座塔在哪里相遇？|用户塔~根据用户和行为生成查询向量|物品塔~为每件物品计算候选向量|检索~比较查询向量与候选向量的内积", "Where the towers meet|User tower~Turn the user and history into a query vector|Item tower~Compute a vector for each candidate|Search~Compare dot products with the query"],
    "part2-two-tower-fm": ["pair", "固定用户后拆开 FM 的分数|用户内部~对同一次请求的所有候选相同|物品内部~只依赖物品时可以预先算好|跨两侧~汇总各侧向量后求内积", "FM terms for a fixed user|User only~Constant across the candidates|Item only~Precompute when independent of the query|Across sides~Take the dot product of the two aggregate vectors"],
    "part2-two-tower-lifecycle": ["path", "哪些计算能提前做？|训练~同时学习两座塔|离线~为物品编码并建索引|在线~计算当前查询并搜索", "What can run in advance?|Training~Learn both towers|Offline~Encode and index items|Online~Encode the query and search"],
    "part3-dcn": ["pair", "DCN 的两条支路|交叉网络~每层重新引入原始输入 x₀|深层网络~逐层变换上层输出|汇合~拼接两路向量进行预测", "Two branches in DCN|Cross network~Reintroduce the original input at each layer|Deep network~Transform the previous layer's output|Merge~Concatenate both representations to predict"],
    "part3-deepfm": ["pair", "DeepFM 共享嵌入，分别打分|FM~偏置、一阶和两两交叉项|深层网络~学习更复杂的组合|预测~相加后通过输出函数", "Shared embeddings in DeepFM|FM~Bias, first-order and pairwise terms|Deep network~Learn more complex combinations|Prediction~Combine scores before the output function"],
    "part3-dien": ["path", "兴趣怎样随行为演变|行为序列~按时间输入|提取~GRU 配合辅助目标|演化~AUGRU 引入候选相关性", "Modelling changing interests|History~Events in order|Extract~GRU and auxiliary objective|Evolve~AUGRU uses candidate relevance"],
    "part3-din-attention": ["pair", "同一段历史，换一个候选|候选是键盘~鼠标和显卡的浏览可能更相关|候选是运动袜~跑鞋的浏览可能更相关", "One history, two candidates|Keyboard~A mouse and graphics card may matter more|Sports socks~The running shoes may matter more"],
    "part3-dsin-session": ["path", "先分会话，再看会话之间的关系|行为~裤子、裤子、长间隔、戒指|会话内~分别学习两次访问的兴趣|会话间~建模兴趣的变化", "Sessions at two scales|Events~Trousers, trousers, long gap, ring|Within visits~Learn local interests|Across visits~Model the change"],
    "part3-esmm": ["path", "点击后购买的概率链|曝光~1000 次展示|点击~100 次，点击率 10%|购买~5 次，点击后转化率 5%", "A click-to-purchase chain|Impressions~1,000 views|Clicks~100, a 10% click rate|Purchases~5, a 5% post-click rate"],
    "part3-esmm-entire-space": ["pair", "分母决定你在预测什么|点击率~100 / 1000 = 10%|点击后转化率~5 / 100 = 5%|点击且转化~5 / 1000 = 0.5%", "Which denominator?|Click rate~100 / 1,000 = 10%|Post-click conversion~5 / 100 = 5%|Click and convert~5 / 1,000 = 0.5%"],
    "part3-fm-family": ["pair", "两两交叉项怎样合并|FM~内积相加|AFM~给不同交互不同的权重|NFM~把交互向量交给神经网络", "Combining pairwise interactions|FM~Sum dot products|AFM~Weight the interactions|NFM~Feed a pooled interaction vector to a network"],
    "part3-fm-interaction": ["pair", "三对内积相加得到 6|A · B~1 × 2 + 3 × 1 = 5|A · C~1 × (−1) + 3 × 1 = 2|B · C~2 × (−1) + 1 × 1 = −1", "Three dot products sum to 6|A · B~1 × 2 + 3 × 1 = 5|A · C~1 × (−1) + 3 × 1 = 2|B · C~2 × (−1) + 1 × 1 = −1"],
    "part3-hmoe": ["path", "跨场景借用信息|专家~提取多种特征|场景塔~按场景学习|融合~区分借用信息和反向更新", "Sharing across domains|Experts~Extract distinct features|Towers~Specialise by domain|Fusion~Separate forward use from gradient flow"],
    "part3-memorization-generalization": ["pair", "遇到没见过的组合|记忆~同一对特征以前一起出现过吗？|泛化~它们与已学过的组合有什么相似处？", "A combination never seen before|Memory~Has this exact pair appeared before?|Generalisation~How does it resemble known combinations?"],
    "part3-mmoe": ["pair", "不同目标怎样使用专家|共享底层~各任务接收相同的底层输出|MMoE~每个任务分别学习混合专家的权重", "Which experts does each task use?|Shared bottom~All tasks receive the same lower representation|MMoE~Each task learns its own mixture weights"],
    "part3-multitask-vs-multiscenario": ["pair", "目标变化还是场景变化？|多任务~在首页分别预测点击与购买|多场景~在首页和搜索页分别预测点击", "What changes?|Multiple tasks~Predict clicks and purchases on the home page|Multiple domains~Predict clicks on home and search pages"],
    "part3-pepnet": ["pair", "PEPNet 的两处门控|EPNet~调节输入嵌入的各个分量|PPNet~调节任务塔的隐层输出", "Two gates in PEPNet|EPNet~Rescale embedding components|PPNet~Modulate hidden activations in task towers"],
    "part3-ple": ["pair", "专家怎样分工|共享专家~提取跨任务信息|任务专家~学习本任务需要的差异|门控~组合本层可用的专家输出", "Expert roles in PLE|Shared~Capture common information|Task-specific~Learn differences for one task|Gate~Mix the available experts at this layer"],
    "part3-shared-bottom": ["path", "两个任务从哪里分开？|输入~同一次曝光的特征|共享底层~学习一份共同表示|分支~点击和转化各有一个预测头", "Where do the tasks split?|Input~Features of one impression|Shared bottom~One common representation|Heads~Separate predictions for clicks and conversions"],
    "part3-star": ["pair", "STAR 的场景适配|共享参数~跨场景共同训练|场景参数~针对当前分区学习|组合~两组权重逐元素相乘", "Domain adaptation in STAR|Shared parameters~Learn across domains|Local parameters~Learn for one domain|Combine~Multiply corresponding weights"],
    "part3-wide-cross-feature": ["path", "记住一组特征的组合|输入~已装应用和候选应用|交叉~两项同时出现时激活|线性项~加上该组合学到的权重", "Remembering a feature pair|Inputs~Installed app and candidate|Cross~Active when both match|Linear term~Add the learned weight for that pair"],
    "part3-wide-deep": ["pair", "两条支路合成一次预测|Wide~利用已见过的交叉特征|Deep~从向量中学习特征组合|输出~汇合两路分数", "Two branches for one prediction|Wide~Use explicit feature crosses|Deep~Learn combinations from vectors|Output~Combine both scores"],
    "part3-wide-deep-deep": ["path", "类别如何进入深层网络|离散编号~用户或物品 ID|嵌入~查表得到稠密向量|深层网络~变换并组合特征", "Categorical features in the deep branch|Identifiers~User or item IDs|Embeddings~Look up dense vectors|Network~Transform and combine"],
    "part3-xdeepfm-cin": ["path", "CIN 如何保留不同阶的交互|第一层~输入向量两两交叉|更深层~再和原始输入交叉|汇总~各层池化结果共同参与预测", "Interaction orders in CIN|First layer~Cross input vectors|Deeper layers~Cross with the original input again|Readout~Pool across multiple layers"],
    "part4-homogenization": ["pair", "同类物品占满首页时|逐项排序~分数靠前的可能全是同一类|整组重排~给不同主题留出位置，检查是否损失过多相关性", "When one category fills the page|Individual scores~The leading items may all look alike|List reranking~Make room for another topic and check the relevance cost"],
    "part4-mmr-greedy": ["path", "每选一件就更新一次惩罚|相关性~0.7 × 候选相关度|重复惩罚~0.3 × 与已选项的最大相似度|下一件~选两者之差最大的一件", "Update the penalty after every pick|Relevance~0.7 × relevance score|Redundancy~0.3 × maximum similarity to a selected item|Next pick~Maximise the difference"],
    "part4-mmr-vs-dpp": ["pair", "两种衡量重复的方法|MMR~与已选物品中最像的那件比较|DPP~用核矩阵子式的行列式为整个集合打分", "Two ways to measure repetition|MMR~Compare with the closest selected item|DPP~Score a set using the determinant of its kernel submatrix"],
    "part4-permutation-influence": ["pair", "三件物品，展示顺序不同|A → B → C~先见 A，只有往下看才见 B|B → A → C~先见 B，A 的曝光机会也跟着变", "Three items, two orders|A → B → C~B depends on scrolling past A|B → A → C~A now depends on scrolling past B"],
    "part4-prm-architecture": ["path", "PRM 怎样给列表重新打分|输入~已有顺序和物品特征|编码~让候选之间交换信息|输出~得到列表内的相对分数", "How PRM rescores a list|Input~Initial order and features|Encode~Let candidates share context|Output~Relative scores in the list"],
    "part4-prs-framework": ["path", "先提出几种排法，再挑一份|候选~同一组物品|PMatch~生成多种排列|PRank~比较整份列表的得分", "Propose orders, then choose one|Candidates~The same items|PMatch~Propose permutations|PRank~Compare whole lists"],
    "part5-coldstart-cb2cf": ["path", "用内容估计新品的协同表示|已有商品~收集内容和协同向量|训练~学习两者之间的映射|新商品~输入内容，估计向量", "Inferring a collaborative vector|Known items~Pair content with collaborative vectors|Train~Learn the mapping|New item~Estimate a vector from content"],
    "part5-coldstart-meta": ["path", "学一个容易更新的起点|初始化~根据属性生成向量|适应~用最初几次交互更新|检验~在后续交互上测效果", "Learning a starting point|Initialise~Use attributes|Adapt~Update with a few events|Evaluate~Predict later events"],
    "part5-coldstart-poso": ["pair", "不同人群，怎样分配模型容量？|专用模块~分别学习不同人群的行为模式|门控~根据当前用户特征组合模块输出", "Allocating capacity across groups|Specialists~Learn patterns for different populations|Gate~Mix outputs using user features"],
    "part5-debias-ips": ["pair", "漏记一星评分造成的偏差|直接平均~21 个一星，99 个五星，均分 4.3|按记录概率还原~21 ÷ 0.07 = 300，99 ÷ 0.99 = 100|加权结果~(300 + 5 × 100) ÷ 400 = 2.0", "When low ratings go missing|Observed~21 one-star and 99 five-star ratings average 4.3|Reweight~21 ÷ 0.07 = 300, 99 ÷ 0.99 = 100|Adjusted~(300 + 5 × 100) ÷ 400 = 2.0"],
    "part5-debias-pal": ["pair", "把位置和兴趣拆开|位置~这个位置被看到的概率|相关性~在看到的条件下点击的概率|点击~在这个模型中，两项相乘", "Separating position and interest|Position~Probability of being seen|Relevance~Probability of a click given a view|Click~Multiply the two under this model"],
    "part5-debias-types": ["path", "推荐结果如何影响下一轮数据|曝光~靠前的位置更容易被看见|记录~看得多，点击机会也多|再训练~已有差异可能继续扩大", "How recommendations shape future data|Exposure~High positions attract attention|Logs~More views allow more clicks|Retraining~Existing gaps can grow"],
    "part5-generative-evolution": ["pair", "生成模型可以用在哪一步？|召回~生成候选物品标识|排序~预测候选相关的动作|整组生成~一次建模多个推荐位置", "Where generation can help|Retrieval~Generate candidate IDs|Ranking~Predict actions for candidates|List generation~Model several positions together"],
    "part5-generative-paradigm": ["pair", "两种得到物品列表的方法|级联~找候选，再逐步打分筛选|生成~根据历史逐步生成标识，再查找物品", "Two ways to produce a list|Cascade~Retrieve and score in stages|Generation~Decode identifiers from history and resolve them to items"],
    "part6-1-discriminative": ["path", "给定候选，逐项比较|同一请求~用户和场景固定|分别打分~对每件候选计算分数|选择~取分数靠前的物品", "Comparing given candidates|Request~Fix user and context|Score~Evaluate each candidate|Choose~Keep the leaders"],
    "part6-1-generative": ["path", "从历史续写物品标识|输入~已有交互|预测~给出下一个符号|继续~把新符号加入前缀", "Generating an item identifier|Input~Previous interactions|Predict~Choose a token|Continue~Append it to the prefix"],
    "part6-1-info-flow": ["pair", "上一步怎样影响下一步？|逐项打分~固定用户信息，换一件候选再算|自回归生成~生成的符号会成为下一步的输入", "What carries over?|Pointwise scoring~Keep the context and score another candidate|Autoregressive generation~Feed each generated token into the next step"],
    "part6-2-arch-compare": ["pair", "历史放在哪里？|编码器与解码器~先编码历史，解码时读取它|单一解码器~把历史作为生成序列的前缀", "Where does history go?|Encoder–decoder~Encode history separately and consult it while decoding|Decoder only~Use history as a prefix for generation"],
    "part6-2-attention-qkv": ["path", "一次注意力计算|Q~当前位置要找什么|K~与查询匹配，计算权重|V~按权重汇总信息", "One attention operation|Q~What the current position seeks|K~Match keys against the query|V~Combine values using those weights"],
    "part6-2-diffusion": ["pair", "两个方向|前向~逐步给干净表示加入噪声|反向~根据学习到的规律逐步去噪", "Two directions|Forward~Gradually add noise to clean representations|Reverse~Learn how to remove it in steps"],
    "part6-3-recommap": ["pair", "推荐任务中的三种训练信号|预训练~根据历史预测下一项|示范~学习合适的推荐回答|偏好~比较同一请求的不同回答", "Training signals in recommendation|Pretraining~Predict what follows a history|Demonstrations~Learn from example recommendations|Preferences~Compare answers for the same request"],
    "part6-3-rlhf-ppo": ["path", "偏好数据到策略更新|比较~同一问题的两个回答|奖励模型~学习给回答打分|PPO~根据反馈更新策略", "From preferences to an update|Compare~Two answers to one question|Reward model~Learn a scoring rule|PPO~Update the policy using feedback"],
    "part6-3-three-stages": ["path", "一条常见的偏好对齐流程|示范~学习怎么回答|偏好对~学习人更喜欢哪个答案|策略更新~让高评价回答更容易出现", "One alignment workflow|Demonstrations~Learn to answer|Preference pairs~Learn which answer people prefer|Policy update~Favour higher rewards"],
    "part6-4-rqopq": ["pair", "同一系列的两款手机如何区分？|层次语义~用多层码字表示共有特征|细节编码~补充颜色、容量等差异", "Distinguishing two similar phones|Hierarchy~Encode shared properties with several code levels|Detail~Preserve distinctions such as colour and storage"],
    "part6-4-tokenizer-paradigm": ["pair", "用什么代表物品？|独立 ID~一件物品一个编号|文本~用词描述物品|语义 ID~多段码字组合表示", "How to name an item|Unique ID~One identifier per item|Text~Describe it in words|Semantic ID~Use a sequence of codes"],
    "part6-4-vqvae": ["path", "离散码怎样保留输入信息|编码~得到连续表示|量化~选择最近的码字|解码~尝试还原输入", "Preserving information in a code|Encode~Continuous representation|Quantise~Nearest codeword|Decode~Reconstruct the input"],
    "part6-rqvae-residual": ["path", "从 5.5 开始逐层扣除|第一层~选 5，剩 0.5|第二层~选 0.4，剩 0.1|重建~5 + 0.4 = 5.4", "Quantising 5.5 in stages|Level 1~Choose 5, leaving 0.5|Level 2~Choose 0.4, leaving 0.1|Reconstruction~5 + 0.4 = 5.4"],
    "part6-transformer-decoder-block": ["path", "解码器中的一层|注意力~读取允许访问的位置|前馈网络~变换每个位置的表示|输出~经残差连接传给下一层", "Inside a decoder block|Attention~Read allowed positions|Feed-forward~Transform each position|Output~Pass on the residual stream"],
    "part7-genrank-action-oriented": ["pair", "四次交互占几个位置？|交织表示~每件物品和动作各占一位，共 8 位|动作导向~把物品信息并入动作表示，共 4 位", "How many positions for four events?|Interleaved~An item and an action each take a slot, giving 8|Action-oriented~Pack item information with its action, giving 4"],
    "part7-genrank-mask": ["pair", "哪些位置可以交流？|历史位置~只能看到自己与更早的记录|候选位置~可读历史，屏蔽其他候选", "Which positions can interact?|History~Read the current and earlier positions|Candidates~See the history but no other candidate"],
    "part7-genrank-position-time": ["pair", "三种时间线索|位置~第几次动作|请求编号~哪些动作来自同一请求|时间~动作间隔了多久", "Three temporal clues|Position~Where the action occurs in the sequence|Request index~Which actions share a request|Time~How far apart the events were"],
    "part7-hstu-architecture": ["path", "在 HSTU 中聚合历史|投影~由输入生成多组向量|聚合~结合内容匹配与相对偏置|输出~门控调节聚合结果", "Aggregating history in HSTU|Project~Form several vectors per input|Aggregate~Use content matches and relative bias|Output~Gate the aggregated signal"],
    "part7-hstu-feature-space": ["pair", "两种组织输入的方式|分组处理~分别处理稀疏、稠密和交叉特征|统一序列~把多类信息表示成一串符号", "Two input layouts|Grouped~Separate sparse, dense and crossed features|Unified~Represent diverse information in a token sequence"],
    "part7-hstu-mfalcon": ["path", "多个候选复用一段历史|公共前缀~识别相同的历史|分批~按可用内存组织候选|隔离~屏蔽候选之间的注意力", "Reuse one history across candidates|Prefix~Identify shared events|Batch~Fit candidates in memory|Isolate~Mask other candidates"],
    "part7-hstu-scaling-curve": ["pair", "横轴每格增加十倍计算量|每日计算量~10³、10⁴、10⁵ PetaFLOPs|HR@100 拟合值~0.2847 → 0.3296 → 0.3745|NE 拟合值~0.5124 → 0.5002 → 0.4880", "Each step multiplies compute by ten|Daily compute~10³, 10⁴, 10⁵ PetaFLOPs|Fitted HR@100~0.2847 → 0.3296 → 0.3745|Fitted NE~0.5124 → 0.5002 → 0.4880"],
    "part7-mtgr-data-arrangement": ["pair", "每次请求中什么是共享的？|历史~用户属性、长期行为和近期交互|候选~每个目标物品各有自己的表示", "What is shared within a request?|History~User attributes, past actions and recent interactions|Candidates~Each target has its own representation"],
    "part7-mtgr-dynamic-mask": ["pair", "读动态掩码|先选一行~确定哪个位置要读取信息|再查各列~标出这一行允许读取的来源", "Reading a dynamic mask|Pick a row~Identify the position making a query|Read across~Find which sources that query may use"],
    "part7-mtgr-gln": ["pair", "归一化用哪组统计量？|合在一起~不同组共同影响均值和方差|分组~各组分别计算均值和方差", "Which statistics are used?|Together~Groups affect the same mean and variance|Grouped~Compute separate statistics for each group"],
    "part7-onetrans-arch": ["pair", "OneTrans 的参数怎样分配|序列位置~行为之间可以共享变换参数|非序列位置~不同类型可有专用参数", "OneTrans parameters|Sequential~Share transformations across events|Non-sequential~Use type-specific parameters"],
    "part7-onetrans-compare": ["pair", "序列和其他特征在哪里汇合？|分开处理~先分别编码，再融合输出|统一处理~在同一组层里交换信息", "When do feature types meet?|Separate~Encode each group before combining outputs|Unified~Exchange information in the same stack"],
    "part7-onetrans-kvcache": ["path", "相同历史，换一批候选|历史侧~计算键和值|缓存~保存仍有效的结果|候选侧~重用键值，计算新查询", "New candidates, same history|History~Compute keys and values|Cache~Keep valid results|Candidates~Reuse them with new queries"],
    "part7-onetrans-pyramid": ["path", "每层保留一半查询，向下取整|第 1 层~1190 → 595|第 2 层~595 → 297|第 3 层~297 → 148|第 4 层~148 → 74", "Keep half the queries and round down|Layer 1~1190 → 595|Layer 2~595 → 297|Layer 3~297 → 148|Layer 4~148 → 74"],
    "part7-rankmixer-arch": ["path", "RankMixer 的信息流|分组~特征变成多个 token|混合~交换不同组的分量|变换~分别处理混合后的表示", "Inside RankMixer|Group~Turn features into tokens|Mix~Exchange components across groups|Transform~Process the mixed representations"],
    "part7-rankmixer-moe": ["pair", "硬件利用率要看什么？|碎片化计算~关注小算子和内存访问|批量计算~比较相同硬件和负载下的吞吐与延迟", "Reading a utilisation comparison|Fragmented work~Inspect small kernels and memory traffic|Batched work~Compare throughput and latency at the same load on the same hardware"],
    "part7-rankmixer-token-mixing": ["pair", "特征怎样跨位置交流？|注意力~计算查询和键的匹配分数|Token Mixing~重新排列各位置的特征分量", "How do positions interact?|Attention~Score query–key matches|Token mixing~Rearrange feature components across positions"],
    "part8-ega-framework": ["pair", "EGA 中的两类决定|生成~哪些内容和创意可以组合？|分配与支付~哪个组合胜出，如何计算费用？", "Two decisions in EGA|Generation~Which content and creative can be paired?|Allocation and payment~Which pair wins and what is charged?"],
    "part8-gpr-beamtrie": ["path", "广告 C 为什么没进入候选？|资格~地区不符，排除 C|搜索~只扩展可投放的前缀|比较~对保留路径比较价值", "Why is ad C missing?|Eligibility~C fails the region check|Search~Expand eligible prefixes|Compare~Evaluate the surviving paths"],
    "part8-gpr-hd": ["path", "分层解码器怎样生成广告|输入~用户、内容、环境、广告|意图~推断当前需求|生成~逐步确定广告标识", "Hierarchical decoding for ads|Input~User, content, context, ads|Intent~Estimate current needs|Generation~Decode the ad ID in stages"],
    "part8-mca-pain": ["pair", "级联系统的三个检查点|计算~多少时间花在阶段之间搬数据？|候选~前面漏了什么？|目标~各阶段的指标是否一致？", "Three checks for a cascade|Compute~How much time goes to moving data?|Candidates~What disappeared early?|Objectives~Do the stages reward the same outcome?"],
    "part8-onerec-arch": ["path", "从历史生成推荐序列|历史特征~整理多个来源的行为|编码器~形成可读取的历史表示|解码器~按前缀生成后续标识", "Generating a recommendation sequence|History~Gather events from several sources|Encoder~Represent the history|Decoder~Extend the output prefix"],
    "part8-onerec-lazy": ["pair", "把计算用在哪里？|历史部分~减少对已有上下文的重复处理|目标部分~把更多计算用于生成下一项", "Where does computation go?|History~Limit repeated work on existing context|Targets~Spend more computation on the next output"],
    "part8-onerec-semantic-id": ["path", "从内容向量到语义 ID|表示~整合内容与交互|量化~分层选择码字|结果~用多个离散编号表示物品", "From content to a semantic ID|Represent~Combine content and interactions|Quantise~Choose codes by level|Output~A sequence of discrete identifiers"],
    "part8-onesearch-arch": ["path", "从检索词到商品|输入~查询与用户上下文|生成~逐段生成商品语义 ID|查表~将 ID 解析成商品", "Searching by generation|Input~Query and context|Generate~Decode a semantic ID|Resolve~Look up the product"],
    "part8-onesearch-khqe": ["pair", "KHQE 的两段编码|前三层~残差量化逐步逼近原向量|后两层~用 OPQ 补充细节", "Two parts of a KHQE code|First three levels~Residual quantisation approximates the vector|Last two levels~OPQ encodes finer details"],
    "part8-onesug-framework": ["path", "一段输入怎样补全为查询|前缀~用户已输入的几个字|扩充~参考共同出现的查询|生成~输出可能的完整检索词", "Completing a partial query|Prefix~What the user typed|Enrich~Consult related queries|Generate~Suggest complete queries"],
    "part9-autonomous-spectrum": ["pair", "如何比较训练方法|示范~训练前是否提供完整示例？|约束~固定哪些作答步骤或格式？|奖励~根据什么结果调整模型？", "Comparing training methods|Examples~Does training use complete demonstrations?|Constraints~Which steps or formats are fixed?|Reward~Which outcomes change the model?"],
    "part9-grpo": ["path", "只看组内中心化这一步|四个奖励~0.8、0.3、0.7、0.2|求均值~2.0 ÷ 4 = 0.5|各减 0.5~+0.3、−0.2、+0.2、−0.3", "The centring step alone|Four rewards~0.8, 0.3, 0.7, 0.2|Mean~2.0 ÷ 4 = 0.5|Subtract 0.5~+0.3, −0.2, +0.2, −0.3"],
    "part9-lcrec-index": ["path", "LC-Rec 如何建立语义索引|文本~编码物品描述|残差~逐层选择码字|索引~按顺序拼接编号", "Building an LC-Rec index|Text~Encode item descriptions|Residuals~Select a code at each level|Index~Join the code IDs in order"],
    "part9-onerec-think-framework": ["path", "OneRec-Think 的三个阶段|物品对齐~关联语言和物品表示|示范学习~利用不同长度的历史|反馈~根据结果优化推荐", "Stages in OneRec-Think|Align~Connect language and item representations|Demonstrate~Use histories of different lengths|Refine~Learn from outcomes"],
    "part9-plum-multimodal": ["pair", "一个物品有哪些信息来源？|文本~标题和描述|视觉~画面中的信息|协同信号~其他用户怎样与它互动", "Three views of an item|Text~Title and description|Vision~Visual information|Collaborative~How people interacted with it"],
    "part9-reasoning-path": ["path", "给推荐理由找证据|记录~用户实际看过什么？|推断~哪些兴趣能解释这些行为？|核对~候选是否符合这些兴趣？", "Checking a recommendation rationale|Record~What did the user view?|Inference~Which interests fit the evidence?|Check~Does the candidate match?"],
    "part9-reczero-template": ["pair", "模板限定了什么？|固定部分~输出格式与步骤顺序|可变部分~在约束内尝试不同的推荐方案", "What does a template constrain?|Fixed~Output format and step order|Variable~Different recommendations within those constraints"],
    "part9-semantic-gap": ["pair", "同一件物品，两种相似性|协同~哪些物品经常被同一群人选择？|语义~哪些物品的内容表达相似？", "Two kinds of similarity|Collaborative~What do the same people choose?|Semantic~Which items express similar content?"],
    "part9-think-ahead": ["path", "哪些前缀可以提前算？|离线~根据已有历史生成前缀|缓存~例如 [2, 3] 和 [5, 1]|在线~结合当前上下文补全", "Computing prefixes ahead of time|Offline~Generate prefixes from history|Cache~For example [2, 3] and [5, 1]|Online~Complete using current context"],
    "part9-uniform-mapping": ["pair", "当多个物品挤到同一个编号|先检查~每个码字分到了多少物品？|再平衡~在匹配质量和使用分布之间取舍", "When codes crowd together|Inspect~How many items map to each code?|Balance~Trade off match quality and code usage"],
    "part10-asymdiffrec": ["pair", "两个方向处理的表示不同|前向~在原始特征上加入扰动|反向~学习补全目标特征", "Different spaces for each direction|Forward~Perturb the input features|Reverse~Learn to complete target features"],
    "part10-diffuasr": ["path", "短历史怎样扩充|已有记录~保留真实交互顺序|生成~合成可能的前序行为|训练~把合成前缀接到真实记录之前", "Augmenting short histories|Events~Keep the observed order|Generate~Sample plausible earlier events|Train~Prepend the synthetic history"],
    "part10-diffusion-taxonomy": ["pair", "在哪里加噪声？|数据空间~直接处理原始表示|潜在空间~先编码，在较紧凑的表示上运行扩散", "Where is noise added?|Data space~Work on the original representation|Latent space~Encode first and diffuse a compact representation"],
    "part10-diffusion-train-sample": ["pair", "一次训练和一次生成|训练~抽取时间步，构造该步的带噪输入|生成~按采样计划逐步去噪", "Training versus generation|Training~Sample a time step and construct a noisy input|Generation~Denoise along a sampling schedule"],
    "part10-dmsg": ["path", "给整组推荐加上条件|要求~读者提出偏好|条件编码~提取约束信息|生成列表~按条件生成整组结果", "Conditioning a slate|Request~Reader preferences|Encode~Represent the constraints|Generate~Produce a list given the conditions"],
    "part10-forward-backward": ["pair", "沿时间轴看噪声|从 0 到 T~逐步扰动交互向量|从 T 到 0~利用模型逐步恢复结构", "Noise along the time axis|From 0 to T~Gradually perturb the interaction vector|From T to 0~Use the model to recover structure"],
    "part10-guidance": ["pair", "两种引导信号|分类器引导~使用单独分类器提供的梯度|无分类器引导~组合有条件和无条件的模型预测", "Two guidance signals|Classifier guidance~Use gradients from a separate classifier|Classifier-free guidance~Combine conditional and unconditional predictions"],
    "part10-parameterization": ["pair", "去噪模型要预测什么？|预测噪声~估计加入了多少扰动|预测原样本~直接估计干净的表示", "Denoising targets|Noise prediction~Estimate the perturbation added|Clean prediction~Estimate the original representation"],
    "part10-sunet": ["path", "不同尺度上的序列特征|下采样~逐步缩短表示|中间层~汇总较大范围的信息|上采样~结合跳连恢复细节", "A sequence at several scales|Downsample~Shorten the representation|Bottleneck~Aggregate broader context|Upsample~Recover detail with skip connections"],
    "part11-architecture-components": ["path", "一次请求经过哪些组件|浏览器~提交请求|后端~读取特征并调用模型|页面~展示返回的影片", "Components on the request path|Browser~Send a request|Backend~Load features and run models|Page~Display returned films"],
    "part11-coldstart": ["pair", "新观众从哪里开始？|没有历史~准备热门候选和探索位置|已选偏好~优先考虑喜欢的类型|积累反馈~根据真实行为调整分配", "A new viewer's first visit|No history~Popular items and exploration|Known preferences~Use selected genres|More feedback~Adjust using actual behaviour"],
    "part11-data-loop": ["path", "一次评分如何影响以后推荐|浏览器~送出评分|服务端~保存事件并更新特征|下次请求~读取更新后的历史", "What changes after a rating?|Browser~Send a rating|Service~Save the event and update features|Next request~Read updated history"],
    "part11-deploy": ["path", "什么时候能启用新版本？|准备~模型、词表、向量和电影 ID|校验~检查维度，试跑预测|切换~验证通过才启用整套文件", "When is a release ready?|Prepare~Model, vocabulary, vectors and IDs|Check~Dimensions and a test prediction|Switch~Activate only a verified set"],
    "part11-deployment-topology": ["pair", "服务如何交换信息|服务网络~后端通过服务名访问数据库、缓存和检索服务|共享目录~训练产物由服务端按版本读取", "How services exchange data|Network~Reach database, cache and search by service name|Shared directory~Read versioned model files"],
    "part11-feature-engineering": ["path", "从评分记录构造样本|编码~按训练词表转换编号|切窗口~前 k 个事件预测下一项|补齐~短序列在左侧填充", "From ratings to examples|Encode~Use the training vocabulary|Window~Predict the next event from k earlier ones|Pad~Extend short histories on the left"],
    "part11-frontend-pages": ["pair", "页面各自负责什么|首页与详情~浏览影片、查看介绍、评分|搜索~查找特定影片|登录与个人中心~识别用户并维护偏好", "What each page does|Home and details~Browse films, inspect and rate|Search~Find a particular title|Sign-in and profile~Identify users and manage preferences"],
    "part11-funnel": ["path", "电影目录怎样缩小|片库~所有可用影片|召回~取 100 部候选|排序~保留 20 部", "Narrowing the film catalogue|Catalogue~Eligible films|Retrieve~100 candidates|Rank~Keep 20"],
    "part11-multirecall": ["path", "三路电影候选怎样合并|来源~向量、相似影片、偏好类目|交替取片~从各路轮流取候选|去重~同一部电影只留一次", "Merging three film lists|Sources~Vectors, similar films and genres|Interleave~Take turns across sources|Deduplicate~Keep one copy per film"],
    "part11-offline-flow": ["path", "离线数据的去向|输入~用户、电影、评分表|处理~切分样本并训练|输出~模型文件和可读取的特征", "Offline data flow|Input~Users, films and ratings|Process~Split examples and train|Output~Model files and serving features"],
    "part11-offline-pipeline": ["path", "哪一步失败就从哪里检查|数据准备~召回与排序各自的样本|训练~分别生成两套模型|发布~核对版本与文件", "Diagnosing the offline pipeline|Prepare~Retrieval and ranking examples|Train~Produce both models|Publish~Check files and versions"],
    "part11-offline-vs-online": ["pair", "同一次评分的两种用途|在线~加入最近观看或评分记录|离线~下一次训练时进入样本集", "Two uses of a rating|Online~Update recent history|Offline~Include it in a later training set"],
    "part11-online-flow": ["path", "一次首页刷新|判断~可用历史是否足够？|检索~合并多路候选|排序~逐项打分再调整列表|返回~补全影片展示信息", "Refreshing the home page|Check~Enough history?|Retrieve~Merge candidates|Rank~Score and adjust the list|Return~Attach film details"],
    "part11-ranking-rerank": ["pair", "第三部喜剧放哪里？|原顺序~A、B、C 都是喜剧，D 是剧情片|调整后~A、B、D、C，前三位覆盖两种类型", "Where does the third comedy go?|Original~A, B and C are comedies. D is a drama.|Adjusted~A, B, D, C puts two genres in the first three slots"],
    "part11-system-architecture": ["path", "两套系统怎样配合|离线训练~生成模型和物品向量|存储~保存同版本文件与特征|在线服务~加载它们并响应请求", "Connecting two systems|Offline~Train models and item vectors|Storage~Keep versions together|Serving~Load and respond"],
    "part11-system-overview": ["path", "从浏览到下一次推荐|观众~浏览、搜索、评分|系统~读取历史并选择影片|观众~看到新片单，产生新反馈", "From browsing to recommendations|Viewer~Browse, search and rate|System~Use history to choose films|Viewer~See a list and give feedback"],
    "part11-tech-stack": ["pair", "排查问题先看哪一层|页面~检查请求参数和展示状态|后端~核对返回值和模型版本|存储~核实历史、缓存与索引", "Locating a problem|Page~Inspect request parameters and UI state|Backend~Check responses and model version|Storage~Verify history, cache and index"],
    "part11-time-boundary": ["pair", "在 12:30 做预测|可以用~12:30 前已知的历史|留作验证~13:00 才出现的评分不能提前写进特征", "Predict at 12:30|Available~History known before the query|Held out~A rating at 13:00 cannot be a feature at 12:30"],
    "part11-training-ranking": ["path", "DeepFM 的影片得分|输入~用户与影片嵌入|两路计算~FM 得 z₁，深层网络得 z₂|输出~sigmoid(z₁ + z₂)", "A DeepFM film score|Input~User and film embeddings|Branches~FM gives z₁ and the deep network z₂|Output~sigmoid(z₁ + z₂)"],
    "part11-training-recall": ["pair", "训练和检索如何衔接|训练~根据观看历史区分目标和抽样候选|离线~为电影生成向量|检索~用用户向量查询电影索引", "From training to retrieval|Training~Distinguish targets from sampled films|Offline~Precompute film vectors|Retrieval~Query the index with a user vector"],
    "part12-ad-evolution": ["pair", "广告交易的单位有什么变化？|按时段~预订一个时段或位置|按曝光~按展示次数计算|程序化交易~针对当前请求选择广告", "What is being traded?|Time~Reserve a time slot or placement|Impressions~Count displays|Programmatic~Select an ad for this request"],
    "part12-allocation-bipartite": ["pair", "供需二部图怎么读|一侧~有投放要求的合约|另一侧~不同类型的展示机会|一条边~这次展示符合该合约条件", "Reading a bipartite allocation graph|One side~Contracts and their requirements|Other side~Types of available impressions|Edge~An impression qualifies for a contract"],
    "part12-attribution-models": ["path", "一条路径，功劳如何分配？|广告 A~看到广告|广告 B~发生点击|广告 C~转化前最后一次广告点击", "One journey, different credit rules|Ad A~Impression|Ad B~Click|Ad C~Last ad click before conversion"],
    "part12-auction-compare": ["pair", "三种支付规则|一价~按自己的中标出价支付|广义二价~参考保住当前排名的门槛|VCG~衡量给其他参与者造成的价值损失", "Three payment rules|First price~Pay the winning bid|GSP~Look at the threshold to retain the position|VCG~Measure the value displaced for others"],
    "part12-bid-stack": ["path", "一次出价如何形成|目标~定义需要的行动|预测~估计行动发生的概率|约束~结合剩余预算决定出价", "Forming a bid|Objective~Define a useful action|Prediction~Estimate its probability|Constraints~Account for remaining budget"],
    "part12-bidding-goals": ["pair", "指标对应哪一步？|点击~用户是否打开？|转化~是否完成目标行动？|价值~行动带来的收益有多大？", "Which event matters?|Click~Did someone open it?|Conversion~Did the intended action occur?|Value~How much was the action worth?"],
    "part12-billing-spectrum": ["pair", "计费由什么触发？|CPM~每千次展示|CPC~每次点击|CPA~每次约定的行动", "What triggers a charge?|CPM~Per thousand impressions|CPC~Per click|CPA~Per agreed action"],
    "part12-calibration": ["path", "预测 90%，实际发生多少？|分桶~收集预测接近 0.90 的样本|观察~实际正例率为 0.70|偏差~高估了 20 个百分点", "Testing a 90% prediction|Group~Scores near 0.90|Observe~Positive rate of 0.70|Gap~20 percentage points too high"],
    "part12-contract-evolution": ["pair", "合约承诺交付什么？|固定广告位~约定展示位置与时间|担保展示~约定符合条件的展示数量", "What is guaranteed?|Fixed placement~A position and time|Guaranteed impressions~A number of eligible displays"],
    "part12-contract-rotation": ["path", "同一个广告位怎样轮替|初始~选择起点|每次请求~前进到下一个广告|到达末尾~回到序列开头", "Rotating a placement|Start~Choose an initial slot|Each request~Advance to the next ad|End~Return to the first slot"],
    "part12-data-market": ["pair", "区分数据角色|来源~谁直接收集了数据？|处理~哪些字段被汇总成受众信息？|使用~哪些用途获得了许可？", "Roles in data use|Source~Who collected the data?|Processing~Which fields were aggregated?|Use~Which purposes were authorised?"],
    "part12-data-sources": ["pair", "信号与推断的距离|搜索~表达当下需求|浏览~可能反映兴趣|购买~记录已发生的行动", "Signals and inference|Search~Current intent|Views~Possible interest|Purchase~An observed action"],
    "part12-dual-pipeline": ["pair", "分配决策的两种时间尺度|离线~根据供给与需求估计资源代价|在线~用预计算的参数处理单次请求", "Two time scales for allocation|Offline~Estimate opportunity costs from supply and demand|Online~Use prepared parameters for each request"],
    "part12-ecosystem": ["path", "一次广告请求经过谁？|媒体侧~提供展示机会|交易平台~传递请求并比较响应|需求侧~评估机会并返回报价", "Participants in an ad request|Publisher~Offers a placement|Exchange~Routes requests and compares responses|Buyer~Evaluates the opportunity and bids"],
    "part12-ecpm-rank": ["pair", "折成每千次展示的预期价值|广告 A~2 × 3% × 1000 = 60|广告 B~5 × 1% × 1000 = 50|广告 C~1 × 8% × 1000 = 80", "Expected value per thousand impressions|Ad A~2 × 3% × 1000 = 60|Ad B~5 × 1% × 1000 = 50|Ad C~1 × 8% × 1000 = 80"],
    "part12-esmm": ["path", "从展示到转化|先点击~P(点击 ∣ 展示)|点击后转化~P(转化 ∣ 点击、展示)|相乘~展示后点击且转化的概率", "From impression to conversion|Click~P(click given impression)|Convert~P(conversion given click and impression)|Multiply~Joint probability given impression"],
    "part12-experiment-layers": ["pair", "分层实验如何分流？|同一层~分组互斥，用户分组保持稳定|不同层~分别分组，检查是否有交互影响", "Traffic in layered experiments|Within a layer~Mutually exclusive, stable assignments|Across layers~Assign independently and check interactions"],
    "part12-fraud-matrix": ["pair", "阅读异常流量报告|先定位~异常集中在曝光、点击还是转化？|再核实~对照正常流量与后续行为，检查误判", "Reading an invalid-traffic report|Locate~Which event shows the anomaly?|Verify~Compare normal traffic and later behaviour to check for false alarms"],
    "part12-frequency-capping-paths": ["path", "同一广告还能再出现吗？|确定范围~用户、广告、时间窗口|统计~窗口内已展示几次|判断~达到上限就跳过", "May this ad appear again?|Scope~User, ad and time window|Count~Previous displays in the window|Decide~Skip once the cap is reached"],
    "part12-gd-allocation": ["path", "担保展示怎样分配|过滤~排除不符合定向条件的合约|比较~查看剩余数量与期限|计数~展示后更新交付进度", "Allocating guaranteed impressions|Filter~Remove ineligible contracts|Compare~Remaining delivery and time|Count~Update progress after display"],
    "part12-gfp-oscillation": ["pair", "一价拍卖为何可能振荡？|落后时~尝试提高报价争取位置|领先时~尝试降低成本，可能再次失去位置", "Why first-price bids may oscillate|Behind~Raise a bid to gain a position|Ahead~Lower costs and risk losing the position again"],
    "part12-gsp-formula": ["path", "不同位置之间的价值折算示例|位置 2~3.0 × 0.20 = 0.60|折到位置 1~0.60 ÷ 0.40|等值点击价~1.50，按示例假设计算", "Example of converting value across positions|Position 2~3.0 × 0.20 = 0.60|At position 1~0.60 ÷ 0.40|Equivalent CPC~1.50 under this example's assumptions"],
    "part12-incrementality-experiment": ["pair", "两组人数相同，随机分组|实验组~120 次转化|对照组~80 次转化|增量估计~120 − 80 = 40 次", "Randomised groups of equal size|Treatment~120 conversions|Control~80 conversions|Estimated lift~120 − 80 = 40 conversions"],
    "part12-label-pollution": ["pair", "没看到结果有两种可能|没有展示~落选的候选没有这次反馈|转化延迟~观察窗口结束时，结果还没回来", "Two reasons for a missing outcome|No impression~An unshown candidate yielded no observed response|Delayed conversion~The outcome arrives after the observation window"],
    "part12-loop-comparison": ["pair", "转化发生在哪里？|闭环~平台内可以直接记录|开环~可能需要等待外部系统回传", "Where is the conversion observed?|Closed loop~Recorded on the platform|Open loop~May depend on reports from another system"],
    "part12-metrics-funnel": ["pair", "指标的分母是什么？|CTR~点击数 ÷ 展示数|点击后 CVR~转化数 ÷ 点击数|CPA~成本 ÷ 目标行动数", "Check each denominator|CTR~Clicks ÷ impressions|Post-click CVR~Conversions ÷ clicks|CPA~Cost ÷ actions"],
    "part12-native-feed-mix": ["pair", "信息流中的两种约束|单条质量~内容对当前读者是否相关？|整页体验~相邻位置是否重复，广告间距是否合适？", "Two feed constraints|Individual quality~Is this relevant to the reader?|Whole page~Check repetition and ad spacing"],
    "part12-native-ocpx-flow": ["pair", "优化目标和计费事件|优化~投放策略希望增加什么结果？|计费~发生哪种事件才产生费用？", "Goal and billing event|Optimisation~Which outcome should delivery favour?|Billing~Which event incurs a charge?"],
    "part12-offline-metric-stack": ["pair", "离线比较模型时|排序~正例能否排在负例前？|校准~预测概率是否接近实际频率？|分组~总体改进是否掩盖了局部退化？", "Comparing models offline|Ranking~Do positives come first?|Calibration~Do probabilities match frequencies?|Segments~Does an overall gain hide a local loss?"],
    "part12-open-loop-mmp-arbitration": ["path", "多个渠道都报告一次转化|收集~整理触点和回传|去重~核对事件是否相同|归因~按规则分配功劳", "When several channels claim one conversion|Collect~Gather touchpoints and reports|Deduplicate~Identify the same event|Attribute~Apply a credit rule"],
    "part12-openrtb-message-contract": ["pair", "请求和响应各说什么？|请求~描述展示机会和允许的素材规格|响应~给出针对该机会的报价与素材信息", "Request and response|Request~Describe the placement and allowed formats|Response~Return the bid and creative details"],
    "part12-pacing-loop": ["path", "花费进度的反馈|目标~此刻计划花多少？|比较~目标减实际花费|调整~修正后续投放节奏", "Budget pacing|Plan~Expected spend so far|Compare~Target minus actual spend|Adjust~Update future delivery"],
    "part12-position-bias": ["pair", "同样的内容，两个位置|靠前~被看见的机会可能更多|靠后~点击少不一定意味着兴趣低", "Same item in two positions|Earlier~May be more visible|Later~Fewer clicks need not mean less interest"],
    "part12-retrieval-boolean-inverted": ["path", "从条件反查广告|匹配~当前请求满足 j₁|倒排表~找到 a₁、a₆、a₇|合并~与其他命中结果去重", "Looking up ads by condition|Match~Request satisfies j₁|Postings~Find a₁, a₆ and a₇|Merge~Deduplicate across matches"],
    "part12-retrieval-funnel": ["path", "一次展示前的筛选|资格~满足定向、预算等约束|召回~缩小候选范围|排序~比较剩余广告", "Filtering before display|Eligibility~Check targeting and budget|Retrieval~Narrow the candidates|Ranking~Compare surviving ads"],
    "part12-rewarded-video-loop": ["path", "激励视频的事件顺序|选择~用户主动选择观看|核实~检查奖励条件是否达成|发放~记录奖励结果", "Events in rewarded video|Choice~Viewer opts in|Verify~Check completion conditions|Grant~Record the reward"],
    "part12-rtb-flow": ["path", "实时竞价中的消息方向|发出请求~媒体提供展示机会|返回出价~买方评估后响应|确定结果~选择并展示素材", "Messages in real-time bidding|Request~Offer an impression|Bid~Buyers evaluate and respond|Result~Select and show a creative"],
    "part12-skan-privacy-attribution": ["pair", "SKAN 4 示例中的三个观察窗口|第一次~第 0–2 天|第二次~第 3–7 天|第三次~第 8–35 天，回传另有延迟", "Three observation windows in the SKAN 4 example|First~Days 0–2|Second~Days 3–7|Third~Days 8–35, with a separate reporting delay"],
    "part12-targeting-behavior-pipeline": ["path", "行为如何形成分组信号|记录~整理事件与时间|汇总~统计窗口内的行为|匹配~检查分组条件是否满足", "From events to audience groups|Record~Events and times|Aggregate~Count actions over a window|Match~Check group criteria"],
    "part12-targeting-taxonomy": ["pair", "定向信号来自哪里？|上下文~当前页面讲什么？|历史行为~过去对什么内容感兴趣？|相似性~哪些群体表现出相近的偏好？", "Sources of targeting signals|Context~What is this page about?|Behaviour~What interested the audience before?|Similarity~Which groups show similar preferences?"],
    "part12-traffic-forecast-index": ["path", "怎样估计可买到的流量？|选择~找出符合条件的历史展示|预测~估计未来可用数量|扣除~考虑已承诺的份额", "Estimating available inventory|Select~Find eligible past impressions|Forecast~Estimate future volume|Subtract~Account for existing commitments"],
    "part12-vcg-externality": ["path", "甲占据第一位带来的外部性|没有甲~3 × 0.4 + 2 × 0.2 = 1.6|甲获胜~他人价值 3 × 0.2 = 0.6|差额~每次展示 1.6 − 0.6 = 1.0", "Externality of the first winner|Without A~3 × 0.4 + 2 × 0.2 = 1.6|With A~Others receive 3 × 0.2 = 0.6|Difference~1.6 − 0.6 = 1.0 per impression"],
    "word2vec-arch": ["pair", "同一段文字，预测方向相反|Skip-Gram~给定中心词，预测附近的词|CBOW~给定上下文，预测中心词", "Two prediction directions|Skip-Gram~Use the centre to predict a neighbour|CBOW~Use context to predict the centre"],
    "word2vec-context": ["pair", "以 loves 为中心，半径为 2|左边~the、cat|右边~the、dog", "Radius 2 around loves|Left~the, cat|Right~the, dog"],
    "word2vec-structure": ["pair", "同一个词在两张表里|中心表 W~查出作为输入的向量|上下文表 Wᶜ~查出作为预测目标的向量", "One word, two tables|Centre table W~Look up the input vector|Context table Wᶜ~Look up the prediction target"],
    "part12-bid-shading": ["pair", "一价拍卖中，出价如何影响预期收益？|出价很低~每次赢得多，却很少能赢|接近估值~更容易赢，赢一次的收益却接近零|折中点~让赢率乘以每次赢得的收益达到最大", "Expected surplus in a first-price auction|Very low bid~A large margin on the rare occasions you win|Close to your value~More wins but almost no surplus per win|Best bid~Maximises the win probability times the margin per win"],
  }
  for (const img of main.querySelectorAll('p > .checkbox-label > img[src$=".svg"], p > img[src$=".svg"]')) {
    const parent = img.closest('p')
    if (parent.children.length !== 1 || parent.textContent.trim()) continue
    const key = img.getAttribute('src').split('/').pop().slice(0,-4)
    const custom = experiments.get(key)
    if (custom) {
      render(parent, custom[0], custom[1],true)
      continue
    }
    const spec = plates[key]
    if (!spec) continue
    const [kind, cn, en] = spec
    const [title,...stages] = t(cn,en).split('|')
    render(parent, title, fig => guide(fig,kind,stages))
  }
})()
