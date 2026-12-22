# One command: evaluate base, control, headwise and elementwise on MATH-500, then print the tables.
#   .\scripts\eval_all.ps1            (Windows PowerShell, from the repo root with the venv active)
$M = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
$A = "--model",$M,"--dataset","math500","--n","100","--max_new_tokens","4096"
python evaluate.py --name r1_base @A
python evaluate.py --name r1_control @A --run outputs/phase3/none_seed42
python evaluate.py --name r1_headwise @A --run outputs/phase3/headwise_seed42
python evaluate.py --name r1_elementwise @A --run outputs/phase3/elementwise_seed42
python compare.py
python analyze_seeds.py --dataset math500 --arm control=r1_control --arm headwise=r1_headwise --arm elementwise=r1_elementwise
python cot_failures.py --names r1_control r1_headwise r1_elementwise
