# DC-M01 / HyAI 双方向連携計画

**状態:** capability-scoped Remote adapter contract added; cryptographic pairing and live MCP transport remain unimplemented  
**追加日:** 2026-11-05  
**前提:** HyAI Bridge / Hybrid-AI-Remote-Desktops のMCP実装・Gateway統合は未完了。現在のHyAI HTTP Bridgeが存在することを、MCP対応済みの証拠として扱わない。

## 目的

DC-MとHybrid AI（HyAI）が、それぞれの実行・記憶・認可境界を維持したまま相互利用できる専用接続を用意する。単に片方からHTTPを叩くのではなく、両者が相手を認証し、許可された機能だけを公開する。

想定する接続方向は2つ。

1. **HyAI → DC-M**: HyAIのLane/外部AI連携からDC-Mの推論・論理メモリ・セッション復元機能をProviderとして利用する。
2. **DC-M → HyAI**: DC-Mの外部実行/接続基盤からHyAIの状態照会・Lane要求・通知・承認付き操作を、HyAIが公開した専用Adapter API経由で利用する。

片方向のみの実装から始めてもよいが、接続契約は最初から双方向を考慮し、APIを別々に無秩序に増やさない。

## 配置と責務

- ai/external/hyai_provider.py: HyAIから呼び出されるDC-M側Provider Adapter。推論要求、応答、公開可能なメモリ連携を担当。
- interfaces/api/hyai_adapter/: DC-MがHyAIに提供する専用API。機能カタログ、推論、メモリ/セッション操作の公開範囲を定義。
- HyAI側: DC-M専用の接続Adapterを用意し、DC-MのAPIをProviderとして登録する。HyAI内部Laneの状態・承認・履歴を正とする。
- 双方のAdapterは、OSコマンドやファイルシステム全体への汎用アクセスをデフォルトで公開しない。

## 相互認証と接続確立

1. 初回ペアリングはローカルまたはユーザー承認付きの安全な経路から開始する。相手の公開鍵/サービスID/許可スコープを双方に登録する。
2. 接続ごとにnonceを含むchallenge-responseを行い、両者が相手を認証する。固定共有パスワードをリクエスト本文に送らない。
3. 通信はTLSを必須とし、ローカル接続でも接続先・証明書/鍵の識別を確認する。公開ネットワーク経由の未認証HTTPは不可。
4. 短命アクセストークンは audience、scope、issued_at、expires_at、nonce、request_id に拘束する。nonce/request_idの再利用を拒否し、時刻ずれ・期限切れ・署名不一致を拒否する。
5. 鍵更新/失効、再ペアリング、端末紛失時の無効化、認証失敗レート制限を仕様化する。APIキーやProvider資格情報を相手側の一般prompt/history/logへ流さない。

具体的な暗号方式・鍵格納場所はAndroid/Termuxと各ホストの安全な機構を調べてから決定する。実装前に「鍵をアプリ/プロセスにどう保護させるか」を確認し、単純な平文ファイルを最終設計にしない。

## 最初に公開する最小Capability

| Capability | 初期権限 | 説明 |
|---|---|---|
| provider.describe | 読取 | モデル/Provider名、対応形式、制約、能力境界 |
| inference.request | 明示許可 | DC-M Providerで推論し、応答と使用量/失敗状態を返す |
| memory.observe | 読取 | 許可された会話/選択メモリの参照 |
| memory.commit | 明示許可 | ユーザー/Policyで許可された記憶候補の保存。自動的な確定記憶にしない |
| session.snapshot | 読取/要求 | 実ランタイムが公開するセッション状態のみ |
| session.restore | 明示許可 | 対象モデル/ランタイムの互換性を検証して復元 |
| hyai.status | 読取 | HyAI Bridge/Laneの状態確認。秘密情報は除く |
| hyai.task.request | 承認付き | HyAI側のタスク/Lane要求を登録。任意shell実行に直結させない |

メモリAPIは、プロンプト履歴・論理メモリ・ランタイムsession/KV状態・物理RAM/テンソル配置を別Capability/証拠層として扱う。API名やレスポンスだけで、実際にはアクセスできないKV cacheやhidden stateを公開したと主張しない。

## 競合・監査・失敗時挙動

- 各要求に一意な request_id と correlation_id を持たせ、再試行の冪等性を定義する。
- Lane、ファイルclaim、DC-M job、sessionの所有者を混同しない。書き込みは対象ごとに所有権/排他を確認する。
- Scope不足、承認不足、期限切れ、再送、バックエンド停止、非対応状態は明示的な失敗コードで返す。暗黙のローカルProviderへの切り替えは禁止。
- 操作監査には主体ID、サービスID、Capability、対象ID、結果、時刻、request IDを残す。Prompt本文、API鍵、認証tokenは記録しない。
- DC-Mのreward/cost分離、学習データのprovenance、昇格・rollback条件をHyAI側の応答で迂回できないようにする。

## 実装順序

- [ ] HyAI / Hybrid-AI-Remote-Desktops側で現在公開中のAPI・MCP Gateway・認証状態を棚卸しする。
- [ ] DC-M内にProvider Capability契約とHyAI専用Adapterのインターフェースを追加する（接続はまだしない）。
- [ ] ペアリング・相互認証・鍵更新・失効の脅威モデルを確定する。
- [ ] provider.describe と疎通/認証テストを実装する。
- [ ] HyAI → DC-Mの inference.request を推論専用として接続する。
- [ ] memory.observe / memory.commit をprovenance付きで接続する。
- [ ] DC-M → HyAIの状態照会/タスク要求を、HyAI側の承認・Lane・claimに接続する。
- [ ] 再送/並列競合/失効/Bridge停止/Provider停止/権限逸脱を含むE2Eテストを追加する。

## 完了条件

双方の相互認証、Capability scope、期限/nonce/replay防止、拒否時のfail-closed、監査記録、再接続/失効テストが実証されるまで「HyAI連携実装済み」と記載しない。MCPツールが登録されただけでは、相互認証・双方向接続の完了とは扱わない。
## 2026-11-09 adapter contract update

`src/foundations/execution/tool_gateway.py` now includes `RemoteToolAdapter`, and `ExternalProviderSession` exposes `remote_call` only when an adapter is explicitly injected. The contract checks a host-supplied authenticated-peer flag, granted capability set, bounded JSON arguments and replay request IDs. This is not the planned cryptographic mutual-auth protocol: no key exchange, signature verification, expiry-bound capability token, key rotation/revocation, live MCP transport, or HyAI peer has been connected. The normal provider initializes `remote_tools=None`, which fails closed.

Do not change the status to integrated until challenge-response/key management and end-to-end HyAI↔DC-M tests in this plan have actually passed.
