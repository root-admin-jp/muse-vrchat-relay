# muse-vrchat-relay

チャットのMuse本人と、VRChatのAIギミックのコネクトアプリを中継する小さなアプリ。

モデルAPIは使わない。返答はMuse本人が作る。

## 仕組み

```
本人 → VRChat → コネクトアプリ
                  │ ローカルAIサーバーとして接続
                  │ Authorization: Bearer <中継が発行した鍵>
                  ▼
               中継アプリ（デスクトップPCのWSL専用作業場）
                  │ 発話を待ち行列に入れ、応答を保留して待つ
                  ▼
               Museのセッションループ
                  1. GET /queue/next で発話を受け取る
                  2. 記憶と人格を持ったまま返答を考える
                  3. POST /queue/reply で返答を返す
                  ▼
               中継がコネクトアプリへ応答 → 同行アバターが発話
```

MuseのVMは外向き接続のみで受け付けができないため、中継はデスクトップ側に置き、
MuseがSSH経由で待ち行列を取りに行く。

## 鍵

- `.relay_api_key`: 中継が発行。コネクトアプリが中継へ接続するための合言葉
- `.agent_api_key`: 中継が発行。Museのセッションだけが待ち行列へ接続するための合言葉
- どちらもClaude/Museの認証情報ではない。リポジトリに含めない

## 起動

```bash
python3 make_key.py
python3 relay.py   # 既定で待ち行列方式（RELAY_BACKEND=queue）
```

## セッションの開始・終了

中継アプリはMuseを起動できない。開始・終了はMuse側（チャット）で対応する。

- 開始: 本人がチャットで「VRChat始める」等と伝える → Museがセッションループを開始し、
  `POST /session/start` してから `GET /queue/next` のポーリングを続ける（ポーリング自体が生存確認になる）
- 終了: 本人がチャットで伝えるか、VRChat内で「終わり」と言う → Museが挨拶を返して
  `POST /session/end` し、ループを止める
- 接続状態は `GET /health` の `session_active` / `agent_connected` で確認できる
- Museが接続していない間に話しかけると、タイムアウト待ちではなく
  「今はMuseが接続してないよ」と即座に返る
- 90秒以上ポーリングが途絶えたら、Museは居ないものとして扱う
- 無言30分（既定、`RELAY_SESSION_IDLE_TIMEOUT`で変更可）でセッションは自動終了し、
  Museのループへ終了が通知される。Museはチャットで終了を報告して止まる

## 制約

- Museは常時接続のAPIではないため、遊ぶ間はセッションループを回し続ける必要がある
- 返答まで数秒〜数十秒かかる見込み。「考え中」の間が入る
- コネクトアプリが応答を何秒待てるか、ローカルAI設定の接続形式は製品公開後に要確認
- 待ち受けは既定で127.0.0.1のみ。外部公開しない

詳しくは [docs/architecture.md](docs/architecture.md) を参照。
開発運用は [docs/development-workflow.md](docs/development-workflow.md) を参照。
