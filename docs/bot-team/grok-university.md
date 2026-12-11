# Grok University の要点

調査日: 2026-12-11

## 公式サイト

- 公式: [Grok University](https://learn.grok.com/)
  Grok Bot と Grok Build の無料のコース・記事・ウェビナーをまとめたサイトです。教材は全部で22件あります（eLearning 6件・記事4件・録画ウェビナー12件）。
- 注意: grokuniversity.com は公式ではありません。サイト自身が「独立したファンプロジェクトで、公式の Grok University は learn.grok.com」と書いています。

## 読めた範囲

- **全文を読めたもの**: 記事4件だけです。
- **概要だけ読んだもの**: eLearning 6件と録画ウェビナー12件です。公開ページには概要・学習目標・対象者しか出ておらず、本編（レッスン・録画・ノート・クイズ）はサインインや登録が必要でした。サインインと登録はしていません。

以下の要点は、全文を読めたものは本文から、それ以外は公開ページの概要文だけから書いています。本編の中身は推測していません。

## 全文を読めた教材（記事4件）

### Grok Bot Best Practices（20のコツ）
https://learn.grok.com/courses/grok-bot-best-practices

- 小さく始める。Bot が重なると、同じ作業が重複したりぶつかったりする。既存の Bot ではできない理由を説明できるときだけ Bot を増やす。全 Bot に役割一覧を渡す。
- 取りまとめ役（Chief of Staff）は「玄関であって関所ではない」。専門の Bot の仕事だと明らかなら、その Bot に直接頼む。
- Bot への引き継ぎは、名前・仕事・説明・やらないことの4つで書く。
- Bot 1体に役割を1つ持たせる。
- 仕事の依頼は、ゴール・材料・制約・成果物の4つで書く。
- 最初の仕事は「繰り返す・今は自分の手が止まっている・何も送らなくても役に立つ」ものが向いている。
- 最初の成果物は、新人の仕事のように確かめる。声をかけ直さずに終わったか、証拠が付いているか、そのまま渡せるか。
- 見せて覚えさせることもできる。できた Skill は「下書き」として扱い、判断のルール・失敗したときの扱い・承認の場面を足す。
- 同じ訂正を2回したらルールにする。長い会話では古い発言が追われにくくなるので、変わる事実はファイルに置く。
- 自分の文体をまとめさせてから下書きさせる。
- 会話で2回うまくいってから Skill にし、そのあとで定期実行にする。
- 定期実行は静かに動かす。変化がなければ通知しない。情報の取得に失敗したら「失敗した」と報告させる。
- 取り消せない操作（送信・公開・購入・削除など）は、毎回承認を求める設定にする。
- 任せる範囲を広げるのは、3回以上うまく動くのを見てから。
- パスワードやログイン情報は人が管理する。全 Bot は1台のコンピュータを共有しているので、1体がログインしたサイトは全 Bot で開ける。
- 仕事の流れはスレッドで分け、Bot は増やさない。
- 週に1回、全 Bot とルーティンを見直す。Bot 同士のやりとりは、問題があるとき以外はさせない。

### Getting Started With Grok Bot in 5 Steps
https://learn.grok.com/courses/getting-started-with-grok-bot-in-5-steps

1. 主な Bot を作り、最初の指示で「仕事と制限」を伝える。
2. メール・カレンダーなどのアプリをつなぐ。
3. 記憶（Bot ごとの事実や好み）と Skill（全 Bot で共有する、繰り返す手順）を使い分ける。
4. ルーティン（決まった時間や出来事で動く処理）を作る。まず会話で動かしてから、ルーティンにする。
5. 2体目の Bot は主な Bot を通して作る。

### AI Adoption Maturity Model
https://learn.grok.com/courses/ai-adoption-maturity-model

- AI の使い方を5段階で分ける: 補助（Assisting）→ 単発の作業（Tasking）→ 操縦（Directing）→ 委任（Delegating）→ 統括（Orchestrating）。
- 委任の段階では、受け入れ基準を付けて非同期の Bot に任せ、あとで確認する。「Bot 1体が仕事を1つ持つ」。
- 「準備ができているか」と「できるか」は別。つまずきに先に名前を付ける。
- 始め方は、自分の段階を見つけ、毎週1つの仕事を1段上のやり方でやってみる。

### AI Durable Skills Framework
https://learn.grok.com/courses/ai-durable-skills-framework

- 道具が変わっても使える力を、AI Thinking（12の力・3領域）と AI Fluency（16の力・4領域）に分けている。
- AI Fluency の4領域:
  - 委任: 何を任せるかを決め、受け入れ基準を先に決める。
  - 指示と文脈: 良い依頼文を書き、繰り返す指示をひな形やルール、Skill にする。
  - 出力の検証: 出力を評価し、一次情報で事実を確かめる。
  - 運用: 複数の Bot をまとめ、ずれてきたら手を入れ、データを守る。
- AI Thinking には、信頼度の見極め、結果への責任、AI を使ったことの開示などが含まれる。

## 概要だけ読んだ教材

### eLearning（6件）

| 分類 | タイトル | 概要に書かれている学習目標（抜粋） |
|---|---|---|
| AI Fluency | AI Foundations | モデルが応答を作る仕組み、モデルの選び方、もっともらしい誤り、使う量とコスト、文脈は作業用の記憶であること、ツールを使うエージェント |
| Grok Bot | Introduction to Grok Bot | 専用の Bot を作りアプリをつなぐ、好み・Skill・ルーティンの保存、許可と承認のルール |
| Grok Bot | Grok Bot for Marketing | 取りまとめ役を中心に専門の Bot へ分ける、公開は自分の「はい」のあとだけ |
| Grok Build | Getting Started With Grok Build | 「完了できる依頼」の書き方、各モードの使い分け、変更の確認と巻き戻し、ルールの保存 |
| Grok Build | Coding Agents | 明確な仕事と適切な文脈、機能を確認できる小さな手順に分ける、書かれたコードの確認とテスト |
| Grok Build | Directing Agents | 各 Bot には必要な文脈だけ渡す、繰り返す指示を共有の Skill とルールにする、1つの仕事を並列に分けて1つの結果として確認する |

### 録画ウェビナー（12件）

| 分類 | タイトル | 概要から読み取れること（抜粋） |
|---|---|---|
| Grok Bot | Meet Grok Bot: Your Team of AI Agents | 「仕事を頼む」から「同僚のような Bot に任せる」への変化 |
| Grok Bot | Grok Bot for GTM | 営業の仕事を役割ごとの Bot で進め、それぞれを専門の同僚として扱う |
| Grok Bot | Grok Bot for Customer Support | 読み取りだけから始め、危ない手順は人が承認し、慣れるにつれてできることを増やす |
| Grok Bot | Grok Bot for Enterprise Teams | 取りまとめ役の Bot が専門の Bot をまとめる、日々の確認は1つのまとめで報告、新しい処理は承認待ちにする |
| Grok Bot | Grok Bot for Financial Services | 組織での管理や規制のある業務向け |
| Grok Bot | Grok Bot for Admins | 組織の管理者向け（ツールの制御、確認の仕組みなど） |
| Grok Bot | Ship Code at Scale with Grok Bot and Cursor | 1つのスレッドで人・Bot・クラウドエージェントが一緒に動く形、信頼を段階的に広げる |
| Grok Bot | SpaceXSI for Higher Education | 大学向け。大事な返信は職員が確認してから出す |
| Grok Build | Cloud Agents and Automations | 複数の仕事を並列に進める、マージ前に確認の証拠を出す、自動化を少しずつ育てる、1会話で1つの仕事 |
| Grok Build | Rules, Skills, and MCPs | ルール・Skill・フック・MCP の使い分け、基準を一度決めておけば毎回そこから始まる |
| Grok Build | Model Selection and Token Efficiency（モデルの選び方とトークン効率） | 使う量とコストの要因、重いモデルが要るときと軽いモデルで足りるとき、うまくいかなくなったら根拠を付けた依頼文でやり直す |
| Grok Build | Grok Build for Admins | 組織の管理者向け |

## 限界

- eLearning 6件の本編とクイズ、録画ウェビナー12件の本編とノートは読んでいません。
- ウェビナーの概要に出てくる「Cursor」は Grok Build の以前の名前だと思われますが、公式ページでの確認はできていません。
