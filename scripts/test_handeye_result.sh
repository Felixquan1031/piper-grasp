#!/usr/bin/env bash
set -uo pipefail
project_dir="/home/user/Eye in hand"
cd "$project_dir" || exit 1
echo '手眼标定固定板测试：只读取已保存的独立验证数据，不连接或移动机械臂。'
PYTHONPATH="$project_dir/src${PYTHONPATH:+:$PYTHONPATH}" "$project_dir/.venv/bin/python" \
    scripts/verify_handeye_offline.py \
    --session data/validate_factory8_20260911 \
    --training-session data/calib_factory8_20260911 \
    --calibration results/eye_in_hand.yaml \
    --output results/handeye_test_latest.yaml
test_status=$?
if [[ "$test_status" -eq 0 ]]; then
    echo 'PASS：已保存的独立姿态通过固定板一致性检查。'
else
    echo 'FAIL：未通过测试，或当前标定尚未完成；请查看上面的原因。'
fi
echo '此测试不等同于现场重新采集，也不证明基座绝对精度或抓取精度。'
if [[ -t 0 ]]; then
    read -r -p '按回车关闭窗口。' unused_reply
fi
exit "$test_status"
