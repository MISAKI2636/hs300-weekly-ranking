"""Regression checks for prediction arguments and portable date splitting."""
import ast,argparse,contextlib,io,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'code/src'))
from config import config
# Execute the real argument function without importing price-provider dependencies.
tree=ast.parse((ROOT/'code/src/improved_pipeline.py').read_text(encoding='utf-8'))
function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='parse_args')
scope={'argparse':argparse,'PIPELINE_CONFIG':config['improved_pipeline']}
exec(compile(ast.Module(body=[function],type_ignores=[]),'<pipeline-parse-args>','exec'),scope)
args=scope['parse_args'](['--predict-only','--no-auto-train-if-missing','--model-dir','isolated'])
assert args.predict_only and not args.auto_train_if_missing and args.model_dir=='isolated'
assert args.n_folds==10 and args.selection_metric=='portfolio_return'
try:
    with contextlib.redirect_stderr(io.StringIO()):scope['parse_args'](['--unknown-parameter'])
except SystemExit as exc:assert exc.code==2
else:raise AssertionError('Unknown option was silently ignored')
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);(root/'input.csv').write_text('股票代码,日期,开盘\n000001,2026-06-01,10\n000001,2026-06-08,11\n',encoding='utf-8')
    cmd=[sys.executable,'-X','utf8',str(ROOT/'code/src/scripts/split_train_test.py'),'--input',str(root/'input.csv'),'--output-dir',str(root/'out'),'--train-start','2026-06-01','--train-end','2026-06-05','--test-start','2026-06-08','--test-end','2026-06-12']
    subprocess.run(cmd,check=True,capture_output=True)
    assert '000001' in (root/'out/train.csv').read_text(encoding='utf-8')
    assert '000001' in (root/'out/test.csv').read_text(encoding='utf-8')
    cmd[cmd.index('--test-start')+1]='2026-06-05'
    result=subprocess.run(cmd,capture_output=True)
    assert result.returncode!=0 and '训练结束日期'.encode() in result.stderr
print('PASS inference args, rejection of unknown args, leading-zero preservation, non-overlapping date ranges')
