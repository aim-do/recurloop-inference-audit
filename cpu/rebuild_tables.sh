#!/bin/bash
# Rebuilds the text tables of results/cpu/ from the stored result files and compares them with the stored tables.
# No model and no weights are needed, only numpy. usage: bash cpu/rebuild_tables.sh   (from the repository root)
PY=${PYTHON:-python3}
R=results/cpu/long_generation; P=$R/per_position; W=results/cpu/reader_writer
T=$(mktemp -d)
$PY -I cpu/show_longgen.py tf last=$R/tf256_last.json:$R/tf1792_last.json far4=$R/tf256_far4.json:$R/tf1792_far4.json \
    far2=$R/tf256_far2.json:$R/tf1792_far2.json first_last=$R/tf256_first_last.json:$R/tf1792_first_last.json > $T/tf_tables.txt
$PY -I cpu/show_longgen.py gen $R/gen08_reference.json last=$R/gen08_last.json far4=$R/gen08_far4.json \
    far2=$R/gen08_far2.json depth4=$R/gen08_depth4.json > $T/gen08_tables.txt
$PY -I cpu/compare_arms.py last=$R/tf256_last.json far4=$R/tf256_far4.json far2=$R/tf256_far2.json first_last=$R/tf256_first_last.json > $T/compare_arms.txt
$PY -I cpu/buildup.py last=256:$P/tf256_last.npz,1024:$P/tf1024_last.npz,1536:$P/tf1536_last.npz,1792:$P/tf1792_last.npz \
    far4=256:$P/tf256_far4.npz,1024:$P/tf1024_far4.npz,1536:$P/tf1536_far4.npz,1792:$P/tf1792_far4.npz \
    far2=256:$P/tf256_far2.npz,1792:$P/tf1792_far2.npz first_last=256:$P/tf256_first_last.npz,1792:$P/tf1792_first_last.npz > $T/buildup.txt
$PY -I cpu/history_cost.py last=$P/tf256_last.npz:$P/tf1792_last.npz far4=$P/tf256_far4.npz:$P/tf1792_far4.npz \
    far2=$P/tf256_far2.npz:$P/tf1792_far2.npz first_last=$P/tf256_first_last.npz:$P/tf1792_first_last.npz > $T/history_cost.txt
$PY -I cpu/tails.py tf_last=$P/tf256_last.npz tf_far4=$P/tf256_far4.npz tf_far2=$P/tf256_far2.npz tf_first_last=$P/tf256_first_last.npz \
    gen_last=$P/gen08_last.npz gen_far4=$P/gen08_far4.npz gen_far2=$P/gen08_far2.npz gen_depth4=$P/gen08_depth4.npz > $T/tails.txt
$PY -I cpu/by_difficulty.py gen_last=$P/gen08_last.npz gen_far4=$P/gen08_far4.npz gen_far2=$P/gen08_far2.npz gen_depth4=$P/gen08_depth4.npz \
    tf_last=$P/tf256_last.npz tf_far4=$P/tf256_far4.npz tf_far2=$P/tf256_far2.npz > $T/by_difficulty.txt
$PY -I cpu/show_roles.py $W $P > $T/tables.txt
bad=0
for f in tf_tables gen08_tables compare_arms buildup history_cost tails by_difficulty; do
    if cmp -s $T/$f.txt $R/$f.txt; then echo "identical  $f.txt"; else echo "DIFFERENT  $f.txt"; bad=1; fi
done
if cmp -s $T/tables.txt $W/tables.txt; then echo "identical  reader_writer/tables.txt"; else echo "DIFFERENT  reader_writer/tables.txt"; bad=1; fi
rm -rf $T
exit $bad
