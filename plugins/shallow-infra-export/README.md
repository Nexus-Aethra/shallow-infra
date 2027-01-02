# shallow-infra-export（导出/兼容前端插件）

`shallow-infra-export` 是 Shallow Infra 的独立导出插件，在**不拥有**模型/显存/运行时的前提下，
通过 Clevis `invoke_raw` 调用唯一的 `/shallow-infra/engine` 插件，对外暴露三种接口：

1. **OpenAI 兼容 HTTP/SSE**：`/v1/chat/completions`、`/v1/completions`、`/v1/models`，另提供
   DeepInfra 风格的 `/v1/openai/...`（及 `/openai/v1/...`）路径别名；支持 tool calling、
   `stop`、`response_format`、`stream_options.include_usage`
2. **Anthropic Messages 兼容 HTTP/SSE**：`/v1/messages`（别名 `/messages`）
3. **原生透传**：`/v1/engine/<method>`、`/v1/engine`，以及 Clevis RPC `engine`

- 插件 ID：`shallow-infra-export`
- mount / provide：`/shallow-infra/export`
- import：`/shallow-infra/engine`（v1，全部 11 个 engine RPC）
- 依赖边界：纯 C++17 + POSIX sockets + `std::thread`，**不链接** engine core / memory /
  model / backend 共享库，不嵌入 `MemoryInstance`/`VramManager`/`EngineRuntime`/模型实现符号，
  不需要 P0/ROCm 环境，也不初始化 GPU。GPU/模型加载完全由 engine 插件在其 `step` 中处理。

## 目录

```
plugins/shallow-infra-export/
├── plugin.clevis                     # manifest（import engine / provide export）
├── generated/cpp/shallow_infra_export.hpp  # clevis sdk generate 产物
├── build_clevis_plugin.sh            # 纯 C++ 构建 + 符号/依赖门禁
├── cpp/
│   ├── export_plugin_entry.cpp       # 插件入口、配置解析、RPC/HTTP 路由、invoke_raw 封装
│   ├── compat.hpp                    # 兼容层公开接口与 Config
│   ├── compat_internal.hpp           # 兼容层内部类型/辅助函数声明
│   ├── compat.cpp                    # 请求解析、思考模板、Qwen4 ChatML 渲染、引擎调用
│   ├── compat_handlers.cpp           # OpenAI / Anthropic 响应与 SSE 格式化
│   ├── http_server.hpp / http_server.cpp  # 自包含 POSIX HTTP/1.1 server
│   └── json.hpp                      # 自包含 JSON 解析/序列化
├── README.md
└── tests/
    ├── test_export_plugin.cpp        # CPU-only dlopen + fake engine + 真实 HTTP 测试
    └── run_tests.sh
```

## 构建与测试

```bash
# 构建（输出 plugins/shallow-infra-export/build/clevis-plugin/libclevis_shallow_infra_export.so）
bash plugins/shallow-infra-export/build_clevis_plugin.sh

# CPU-only 测试（会重新构建、用 clevis sdk generate 校验 manifest、再跑 dlopen/HTTP 测试；
# 包含 test_export_plugin 与 test_export_tools 两个测试二进制）
bash plugins/shallow-infra-export/tests/run_tests.sh
```

构建脚本会用 Clevis CLI 重新生成 `generated/cpp/shallow_infra_export.hpp`（没有 CLI 时回退到
已签入的头文件），编译 `cpp/*.cpp` 为 `g++ -O3 -std=c++17 -fPIC -pthread -shared`，并做门禁：

- 动态导出符号只允许 `clevis_plugin_entry` / `clevis_plugin_descriptor`（弱符号除外）；
- 不得出现 `MemoryInstance`/`VramManager`/`EngineRuntimeC|D`/`si_memory_instance_create`/
  `si_model_qwen4_*`/`si_mi50_*`/`si_hip_gfx906_*` 符号；
- `readelf -d` 不得依赖 engine core / memory / model / backend 库。

测试不启动 `llama-server`、不监听 8080、不跑 GPU：dlopen 真实插件，用 fake
`HostApi::invoke` 按 bincode `RpcRequest/RpcResponse`（含 `Option` 单字节 tag）返回模拟 engine
JSON；配置 `"listen":"127.0.0.1:0"` 绑定临时端口，通过插件 RPC `info` 读取实际端口后，用
POSIX socket 发送真实 HTTP 请求覆盖：`/health`、`/v1/models`、chat/completions 非流式与 SSE、
`/v1/completions`、`/v1/messages` 非流式与 Anthropic SSE 事件顺序、`/v1/engine/<method>` 与
`/v1/engine` 透传、api_key 拒绝/放行（Bearer 与 `x-api-key`）、400/401/404/405 错误格式、
engine 错误映射、`listen:"off"`、以及 `api.destroy()` 后端口关闭。

## 配置

插件 config 是 JSON 对象（Clevis `clevis config set shallow-infra-export --file cfg.json` 传入的
原始字节；空 config 使用默认值）。字段优先级：config JSON > 环境变量 > 默认值。

| 字段 | 环境变量 | 默认值 | 说明 |
| --- | --- | --- | --- |
| `listen` | `SI_EXPORT_LISTEN` | `127.0.0.1:18080` | HTTP 监听地址 `host:port`；`127.0.0.1:0` 取临时端口（用 RPC `info` 查询 `port`）；`off`/`disabled`/`none`/`false` 禁用 HTTP，不启动线程 |
| `api_key` | `SI_EXPORT_API_KEY` | 空（不鉴权） | 非空时除 `/health` 外所有 HTTP 接口需 `Authorization: Bearer <key>` 或 `x-api-key: <key>` |
| `model` | `SI_EXPORT_MODEL` | `qwen4-35b-a3b` | `/v1/models` 与请求未带 `model` 时的默认模型名 |
| `engine_service` | — | `/shallow-infra/engine` | 内部调用的 engine 服务路径 |
| `model_dir` | — | 未设置（不并入） | 并入 OpenAI/Anthropic → engine `step` payload |
| `gpu` | — | 未设置（不并入） | 布尔，并入 step payload |
| `threads` | — | 未设置（不并入） | 正整数，并入 step payload |
| `mtp` | — | 未设置（不并入） | 正整数默认值，并入 step payload（请求未给 `mtp`/`draft_d` 时生效；也接受别名 `draft_d`） |
| `enable_thinking` | `SI_EXPORT_ENABLE_THINKING` | 未设置（默认非思考） | 思考模式默认开关（bool 或 0/1）；请求字段优先 |
| `reasoning_effort` | `SI_EXPORT_REASONING_EFFORT` | 未设置（默认 `off`） | 思考强度默认值：`xhigh`/`high`/`low`/`off`（兼容 `none`/`minimal`/`medium` 别名）；请求字段优先 |
| `preserve_thinking` | `SI_EXPORT_PRESERVE_THINKING` | 未设置（模板默认 true） | 是否在多轮历史中保留最后一条 user 之前的 assistant 思考内容 |

示例 `cfg.json`：

```json
{
  "listen": "127.0.0.1:18080",
  "api_key": "secret",
  "model": "qwen4-35b-a3b",
  "engine_service": "/shallow-infra/engine",
  "model_dir": "/home/wpp/models/Qwen4-35B-A3B-UD-Q4_K_XL",
  "gpu": true,
  "threads": 10,
  "mtp": 0,
  "enable_thinking": false,
  "reasoning_effort": "off",
  "preserve_thinking": true
}
```

注意：配置里的 `model`/`model_dir`/`gpu`/`threads`/`mtp` 只影响 OpenAI/Anthropic 兼容接口构造的
`step` payload；`enable_thinking`/`reasoning_effort`/`preserve_thinking` 只影响 OpenAI/Anthropic
接口渲染的 Qwen4 chat template 默认值；原生透传 `/v1/engine/*` 将请求 body **原样**发给 engine，
不注入默认值。

## OpenAI 兼容接口

### `GET /health`

无需 api_key，返回 `200` JSON，例如：

```json
{"ok":true,"status":"ok","plugin":"shallow-infra-export","version":"0.1.0","http":true,"port":18080,"model":"qwen4-35b-a3b"}
```

### `GET /v1/models`（别名 `GET /models`）

```json
{"object":"list","data":[{"id":"qwen4-35b-a3b","object":"model","created":0,"owned_by":"shallow-infra"}]}
```

### `POST /v1/chat/completions`

请求字段：`model`（可选）、`messages`（必填，role 支持 system/user/assistant/developer/tool；
`content` 可为字符串或 `[{"type":"text","text":"..."}]` 数组；assistant 带 `tool_calls` 时
`content` 可为 null/省略）、`max_tokens`（默认 16，clamp 到 1..8192；缺省时也接受 OpenAI 新字段
`max_completion_tokens` 作为别名）、`stream`（bool）、`temperature`/`top_p`/`top_k`/`seed`/
`presence_penalty`/`frequency_penalty`/`repetition_penalty`（校验类型/范围，greedy 下不生效）、
`n`（仅支持 1；`n>1` 返回 400）、`stop`（字符串或字符串数组，命中后截断文本，`finish_reason=stop`）、
`stream_options.include_usage`（bool，流式末尾追加 usage chunk）、`response_format`
（`text`/`json_object`/`json_schema`；通过附加 system 指令做 best-effort 约束，不是语法级 guided
decoding）、可选 `mtp`/`draft_d`（数字，>0 时透传给 engine `step`，engine 走 `generate_mtp`）、
思考字段 `enable_thinking`（bool）、`reasoning_effort`（`xhigh`/`high`/`low`/`off`，兼容
`none` → `off`、`minimal` → `low`、`medium` → `high`）、`preserve_thinking`（bool）；也接受
`chat_template_kwargs` 对象内的同名字段（顶层字段优先）。assistant 历史消息可带
`reasoning_content`（或 `reasoning`）字符串，会被渲染进 assistant 消息的 `thinking` 标签，受
`preserve_thinking` 控制。

Tool calling 字段：`tools`（OpenAI `[{"type":"function","function":{name,description,parameters}}]`，
也兼容 legacy `functions`）、`tool_choice`（`auto`/`none`/`required`/`{"type":"function",
"function":{"name":"..."}}`；兼容 legacy `function_call`）、`parallel_tool_calls`（false 时输出
裁剪为 1 个 tool call）。工具定义按 Qwen4 GGUF 模板渲染到首个 system 消息的 `# Tools` 区块；
assistant 历史 `tool_calls` 渲染为 Qwen 的 `<tool_call>/<function=...>/<parameter=...>` 特殊
token 格式；`role:"tool"` 消息按前一条 assistant `tool_calls[].id` 顺序重排（使用
`tool_call_id`）。模型输出中的 `<tool_call>` 区块会被解析为 OpenAI `message.tool_calls`（`id`
为 `call_...`、`type:"function"`、`function.arguments` 为 JSON 对象字符串，参数值尝试 JSON
类型推断，否则保留字符串），并从 `content` 中剥离；`finish_reason` 为 `tool_calls`。SSE 流在
内容/reasoning delta 之后发送 `delta.tool_calls` chunk。未提供 `tool_choice` 且无 tools 时
不影响既有行为。

按模型 GGUF 内建 Qwen4 chat template（文本子集）渲染，始终先注入 effort system 消息：

```
<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n
<|im_start|>{role}\n{content}<|im_end|>\n...
<|im_start|>assistant\n<think>{reasoning}</think>{content}<|im_end|>\n
<|im_start|>assistant\n<think>       # add_generation_prompt；effort=off 时追加 </think>
```

导出默认 `reasoning_effort=off`（向后兼容）；请求显式给 `enable_thinking:true` 或
`reasoning_effort` 非 `off` 时进入思考模式。思考输出按 `</think>` 拆分：`content` 返回最终
答案，`reasoning_content` 返回思考内容；生成被 max_tokens 截断在思考中时 `content` 为空、
`reasoning_content` 保留已生成部分。SSE 在内容 delta 之前发送 `delta.reasoning_content`。

非流式返回标准 `chat.completion`：

```json
{"id":"chatcmpl-...","object":"chat.completion","created":1798800000,"model":"qwen4-35b-a3b",
 "choices":[{"index":0,"message":{"role":"assistant","content":"..."},"finish_reason":"stop"}],
 "usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}
```

`finish_reason` 取值：`stop`（正常/EOS/命中 stop 序列）、`length`（达到 `max_tokens`）、
`tool_calls`（解析到工具调用）。tool call 响应示例：

```json
{"id":"chatcmpl-...","object":"chat.completion","choices":[{"index":0,
 "message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_...",
 "type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}}]},
 "finish_reason":"tool_calls"}],"usage":{"prompt_tokens":20,"completion_tokens":12,"total_tokens":32}}
```

`stream:true` 返回 `Content-Type: text/event-stream`（`Cache-Control: no-cache`），每块为
`chat.completion.chunk`，以 `data: [DONE]` 结束：

```
data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":1798800000,"model":"qwen4-35b-a3b","choices":[{"index":0,"delta":{"role":"assistant","content":""},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":1798800000,"model":"qwen4-35b-a3b","choices":[{"index":0,"delta":{"content":"..."},"finish_reason":null}]}

data: {"id":"chatcmpl-...","object":"chat.completion.chunk","created":1798800000,"model":"qwen4-35b-a3b","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}

data: [DONE]
```

curl 示例：

```bash
curl -s http://127.0.0.1:18080/v1/chat/completions \
  -H 'Authorization: Bearer secret' -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"你好"}],"max_tokens":16}'

curl -N http://127.0.0.1:18080/v1/chat/completions \
  -H 'Authorization: Bearer secret' -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"你好"}],"max_tokens":16,"stream":true}'
```

### `POST /v1/completions`

请求字段：`prompt`（必填，字符串或字符串数组，**原样**作为 engine `prompt`，不套 ChatML；数组
时按 `choices[i].index` 返回多个结果）、`model`、`max_tokens`（默认 16，clamp 1..8192）、
`stream`、`stop`、`stream_options.include_usage`、`temperature` 等采样参数（校验后 greedy 忽略）、
`mtp`/`draft_d`。
非流式返回 `text_completion`，流式返回 `text_completion` SSE chunk 并以 `data: [DONE]` 结束：

```
data: {"id":"cmpl-...","object":"text_completion","created":1798800000,"model":"qwen4-35b-a3b","choices":[{"text":"...","index":0,"logprobs":null,"finish_reason":null}]}

data: {"id":"cmpl-...","object":"text_completion","created":1798800000,"model":"qwen4-35b-a3b","choices":[{"text":"","index":0,"logprobs":null,"finish_reason":"stop"}]}

data: [DONE]
```

## Anthropic Messages 兼容接口

### `POST /v1/messages`（别名 `POST /messages`）

请求字段：`model`、`max_tokens`（默认 16，clamp 1..8192）、`messages`（role 仅支持 `user`/
`assistant`，content 为字符串或 text block 数组；assistant 历史还可含 `thinking` block）、
`system`（字符串或 text block 数组，若存在且非空则在 effort system 消息之后加一条
`<|im_start|>system\n...<|im_end|>\n`）、`stream`、`stop_sequences`（字符串数组，命中后截断
输出并返回 `stop_reason:"stop_sequence"` 与命中的 `stop_sequence`）、`temperature`（忽略）、
`thinking`（`{"type":"enabled"|"disabled",
"budget_tokens":N?}`；enabled 等价于开启思考，disabled 等价于 `off`；也可传 `reasoning_effort`
覆盖强度）。`anthropic-version` 请求头可接受并忽略。

非流式返回（开启思考且存在思考内容时会先返回一个 `thinking` block）：

```json
{"id":"msg_...","type":"message","role":"assistant","model":"qwen4-35b-a3b",
 "content":[{"type":"thinking","thinking":"...","signature":""},
            {"type":"text","text":"..."}],
 "stop_reason":"end_turn","stop_sequence":null,
 "usage":{"input_tokens":3,"output_tokens":2}}
```

`stream:true` 按 Anthropic SSE 顺序输出（每个事件含 `event:` 行与 `data:` JSON 行，空行分隔）；
开启思考且存在思考内容时，先输出 index 0 的 `thinking` block（`content_block_start` 含
`signature:""`、`content_block_delta` 含 `thinking_delta`、`content_block_stop`），再输出 index 1
的 text block，其余事件顺序不变：

```
event: message_start
data: {"type":"message_start","message":{"id":"msg_...","type":"message","role":"assistant","model":"...","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":3,"output_tokens":0}}}

event: content_block_start
data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"..."}}

event: content_block_stop
data: {"type":"content_block_stop","index":0}

event: message_delta
data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}

event: message_stop
data: {"type":"message_stop"}
```

curl 示例：

```bash
curl -s http://127.0.0.1:18080/v1/messages \
  -H 'x-api-key: secret' -H 'anthropic-version: 2023-06-01' \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","max_tokens":16,"system":"You are helpful.","messages":[{"role":"user","content":"你好"}]}'
```

鉴权：配置了 `api_key` 时，Anthropic 接口与 OpenAI 接口一样接受 `x-api-key: <key>` 或
`Authorization: Bearer <key>`；失败返回 401（OpenAI 路径为
`{"error":{"message":...,"type":"invalid_request_error","param":null,"code":null}}`，Anthropic
路径为 `{"type":"error","error":{"type":"authentication_error","message":...}}`）。`/health`
永远放行。其它 4xx 请求错误均返回对应风格的错误 JSON。

## 原生 engine 透传

- `POST /v1/engine/<method>`：请求 body 原始字节直接作为 engine RPC payload（不解析、不改写），
  返回 engine 原始 JSON bytes。例如：

  ```bash
  curl -s http://127.0.0.1:18080/v1/engine/step \
    -H 'Authorization: Bearer secret' -H 'Content-Type: application/json' \
    -d '{"prompt":"The capital of France is","max_tokens":16}'
  ```

- `POST /v1/engine`：body 为 `{"method":"step","payload":{"prompt":"..."}}`；`payload` 为对象/
  数组时序列化为紧凑 JSON，为字符串时直接取字符串字节，缺省/`null` 时传空 payload。
- `GET /v1/engine/info`、`GET /v1/engine/state`（以及任意 `GET /v1/engine/<method>`，payload 为
  空）无需 body。

## Clevis RPC 方法（`/shallow-infra/export`）

| 方法 | payload | 返回 |
| --- | --- | --- |
| `info` | 忽略/`{}` | 插件信息、监听地址、实际 `port`、`http`、`model`、`engine_service`、endpoints、rpc_methods |
| `health` | 忽略 | `{"ok":true,"status":"ok",...}` |
| `models` | 忽略 | OpenAI models list JSON |
| `chat_completions` | OpenAI chat 请求 JSON | 非流式 `chat.completion` JSON；`stream:true` 返回 OpenAI SSE **文本 body** |
| `completions` | OpenAI completions 请求 JSON | 非流式 `text_completion` JSON；`stream:true` 返回 OpenAI SSE 文本 body |
| `messages` | Anthropic messages 请求 JSON | 非流式 message JSON；`stream:true` 返回 Anthropic SSE 文本 body |
| `engine` | `{"method":"step","payload":{...}}` | engine 原始 JSON bytes（`payload` 规则同 HTTP `/v1/engine`） |

非法请求通过 `RpcFailure` 返回 `INVALID_ARGUMENT`/`NOT_FOUND` 等错误码；engine 失败原样传播
`RpcFailure`（`BAD_REQUEST`/`ENGINE_ERROR`/...）。

内部调用实现：`HostContext::invoke_raw` 构造 bincode `RpcRequest`（`u32 version=1, u64 id,
string service, string method, bytes payload`）调 `/shallow-infra/engine`，解码
`encode_response(id, ok, payload, error)` 格式的 `RpcResponse`（含 `Option<RpcError>` 的
**单字节** tag），返回 payload 字节或抛出 `RpcFailure`。engine 调用由插件内互斥量串行化。

## 部署与 Clevis 授权（grant）注意事项

1. 将 `plugin.clevis`、构建产物 `libclevis_shallow_infra_export.so` 按现有插件布局放入 Clevis
   host 的插件目录（如 `$CLEVIS_PLUGIN_DIR/shallow-infra-export/`），同进程还需加载
   `shallow-infra-engine`（以及其所需 model/backend 插件）。插件启动时会同步绑定 HTTP 端口；
   bind 失败会导致插件加载失败（先检查端口占用；测试/多实例可用 `listen:"127.0.0.1:0"` 或
   `"off"`）。
2. 配置：`clevis config set shallow-infra-export --file cfg.json`（主机需支持 config 命令；
   写入的是插件 config state），随后 `clevis plugin reload shallow-infra-export` 或重启 host
   使配置生效。环境变量 `SI_EXPORT_LISTEN` / `SI_EXPORT_API_KEY` / `SI_EXPORT_MODEL` 可在
   config 未提供对应字段时作为回退。
3. 授权：
   - 外部调用方（如 `cli`）调用导出 RPC 需授权：
     `clevis grant cli /shallow-infra/export`；
   - 导出插件通过 host `invoke` 调 `/shallow-infra/engine`，需要该调用被 host 权限策略允许：
     manifest 已声明 `import /shallow-infra/engine 1`（含全部方法），若 host 仍按 caller 主体
     校验 grant，需要为 `shallow-infra-export` 授予 engine 服务权限，例如
     `clevis grant shallow-infra-export /shallow-infra/engine`；否则调用会返回
     `PERMISSION_DENIED`（HTTP 映射为 403 / RPC `PERMISSION_DENIED`）。
   - `/health` 仅豁免 HTTP 层 `api_key`，Clevis RPC 调用仍受 Clevis grant 控制。
   - 可用 `clevis plugin status` 确认插件处于 accepting，构建/测试中的
     `clevis sdk generate plugins/shallow-infra-export --lang cpp --mode server --out <tmp>`
     会校验 manifest 与接口 hash（本插件 `interface_hash=0xa649e63f08c6e2ab`）。
4. 安全提示：HTTP 是明文 HTTP/1.1（无 TLS），`api_key` 仅做精确 token 比对；生产环境请只绑定
   `127.0.0.1` 或置于可信反向代理之后。

## 限制与已知行为

- engine `step` 当前一次性返回完整生成文本（非增量 token 流）。因此 `stream:true` 的 SSE 在
  engine 返回后按 SSE 协议格式发送（reasoning/content/tool_calls chunk 集中在生成完成后），
  格式与事件顺序兼容 OpenAI/Anthropic 客户端，但不是逐 token 实时流；如需真实增量流需
  engine 提供流式 `step`/token 回调。
- 采样固定 greedy；`temperature`/`top_p`/`top_k`/`seed`/penalty 仅做类型/范围校验后忽略；
  `n>1` 明确返回 400；`logprobs` 返回 `null`（不具备 logits logprob 导出）。
- `response_format` 通过 system 指令做 best-effort 约束，不是语法级 guided decoding（不保证
  100% 合法 JSON）；`stop` / Anthropic `stop_sequences` 在生成文本上做字符串级截断。
- Tool calling：支持 Qwen4 GGUF 模板的 `<tool_call>/<function=...>/<parameter=...>` 一组特殊
  token（含零宽空格）格式；`tool_choice:"required"` / 指定函数通过附加 system 指令与裁剪工具
  列表近似约束；`parallel_tool_calls:false` 在解析后裁剪为 1 个 call；不支持自定义/非 Qwen
  工具格式，Anthropic `/v1/messages` 的 `tools` 字段暂未实现；不支持多模态内容块（非
  text/thinking 内容块返回 400）。
- `max_tokens` 被 clamp 到 `1..8192`（export/engine/model 三处上限一致；超过时按上限截断，
  `finish_reason=length`）；请求 `mtp`/`draft_d` > 0 透传，engine 会 clamp 到 0..16 并在 >0
  时走 `generate_mtp`。
- 长上下文：Qwen4 GGUF 元数据 `context_length=1,048,576`；运行时容量由
  `SI_W5_POSITIONS`（默认 64，**服务启动必须显式调大**，如 131072 覆盖 100k 以内）与
  `SI_KV_PAGES_PER_LAYER`（每层物理 KV 页数，页大小由 `page_tokens=16` 决定；131072 positions
  对应 8192 逻辑页，建议显式设置 8192 避免默认 2× 逻辑页占满 HBM 挤压 expert cache）控制。
  100k 上下文 prefill 额外需要 `SI_PREFILL_CHUNK_TOKENS=256`（512 在 compat scratch 512 MiB
  下与 MoE 临时区合计会超出池容量；分发版把 compat 池默认提升到可用 room 的 3/4、上限
  512 MiB）。长上下文会提高 `w4_control`（`assign_cap = max_positions`）与 indexer/MTP KV
  显存占用，自动 expert 槽数会相应下降；建议启动前核对显存预算日志。
- HTTP server 仅支持 `Content-Length` 请求体（拒绝 `Transfer-Encoding: chunked`，400），响应
  统一 `Connection: close`，请求体上限 16 MiB；不支持 HTTPS/TLS。
- `listen:"off"` 时仅提供 Clevis RPC（含 SSE 文本 body 返回），无 HTTP 端口/线程。
