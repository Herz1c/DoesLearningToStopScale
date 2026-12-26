# Sourced by the tc_bench chains. start_server <model> <port> <cards> <log> [extra vllm args...]; stop_servers.
#
# The flags are the ThinkingCap model card's recommended vLLM command plus the post's settings: bf16 weights and
# KV cache, the full 262,144-token window, MTP speculative decoding with 3 draft tokens, the qwen3 reasoning
# parser and the qwen3_xml tool parser. Sampling is sent with every request (generate.py), not set here.
# MAX_NUM_SEQS (default 128) caps concurrent sequences: every running sequence also holds the recurrent state of
# the 48 linear-attention layers, so more is not always faster; the smoke test prints the KV-cache use to tune it.
SERVERS=()

start_server() {
    local model=$1 port=$2 cards=$3 log=$4; shift 4
    local tp; tp=$(echo "$cards" | tr ',' '\n' | wc -l)
    # setsid: the server and its engine processes form their own process group, stopped together below
    CUDA_VISIBLE_DEVICES=$cards setsid nohup vllm serve "$model" --served-model-name "${SERVED:-tc}" --port "$port" \
        --dtype bfloat16 --kv-cache-dtype auto --max-model-len 262144 --tensor-parallel-size "$tp" \
        --gpu-memory-utilization "${GPU_MEMORY:-0.92}" --max-num-seqs "${MAX_NUM_SEQS:-128}" \
        --enable-prefix-caching --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_xml \
        --speculative-config '{"method":"mtp","num_speculative_tokens":3,"draft_sample_method":"probabilistic"}' \
        --trust-remote-code "$@" > "$log" 2>&1 < /dev/null &
    local pid=$!
    SERVERS+=("$pid")
    echo "[$(date '+%m-%d %H:%M:%S')] vllm serve $model on card(s) $cards, port $port (pid $pid, log $log)"
    for _ in $(seq 1 180); do                  # up to 30 min: first start compiles kernels and CUDA graphs
        if curl -sf "http://127.0.0.1:$port/health" > /dev/null; then
            echo "[$(date '+%m-%d %H:%M:%S')] server on port $port ready"
            grep -a -E "KV cache|Maximum concurrency|GPU KV cache size" "$log" | tail -3
            return 0
        fi
        kill -0 "$pid" 2>/dev/null || { echo "server on port $port died - last lines of $log:"; tail -30 "$log"; return 1; }
        sleep 10
    done
    echo "server on port $port not ready after 30 min"; tail -30 "$log"; return 1
}

stop_servers() {
    # Whole process groups: on 2026-11-17 an engine process outlived its parent and kept 121 GiB of the card.
    # Only our own groups - another job of the same user may run a server on the same node.
    for pid in "${SERVERS[@]}"; do kill -TERM -- "-$pid" 2>/dev/null; done
    for pid in "${SERVERS[@]}"; do
        for _ in $(seq 1 60); do kill -0 -- "-$pid" 2>/dev/null || break; sleep 2; done
        kill -KILL -- "-$pid" 2>/dev/null
    done
    SERVERS=()
}
