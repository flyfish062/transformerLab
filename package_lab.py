"""从同一组文件构建单页、纯网页包、公开源码包和本地完整包。"""
import base64
import json
import re
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
WEB = ROOT / 'web'
NB = 'ModelArts_Transformer.ipynb'
SCRIPTS = ['notebook.js', 'model.js', 'comparison.js', 'engine.js', 'app.js']
ASSETS = ['index.html', 'style.css', NB, *SCRIPTS]


def single_page():
    html = (WEB / 'index.html').read_text('utf8')
    css = (WEB / 'style.css').read_text('utf8')
    html = html.replace('<link rel="stylesheet" href="style.css">', '<style>' + css + '</style>')
    for name in SCRIPTS:
        source = (WEB / name).read_text('utf8')
        tag = r'<script src="' + re.escape(name) + r'(?:\?[^"]*)?"></script>'
        html, count = re.subn(tag, lambda _: '<script>' + source + '</script>', html)
        if count != 1:
            raise ValueError(f'网页脚本引用异常：{name}')
    return html


def archive(target, base, files, prefix=''):
    tmp = target.with_suffix('.zip.tmp')
    with ZipFile(tmp, 'w', ZIP_DEFLATED) as z:
        for name in files:
            z.write(base / name, prefix + name)
    with ZipFile(tmp) as z:
        if z.testzip() is not None:
            raise ValueError(f'{target.name} 校验失败')
    tmp.replace(target)
    print(target.name, len(files), 'files verified')


def main():
    model = json.loads((WEB / 'model.js').read_text('utf8').removeprefix('globalThis.model='))
    report = json.loads((WEB / 'comparison.js').read_text('utf8').removeprefix('globalThis.comparison='))
    if (not report or report['id'] != model['info']['id'] or len(report['cases']) != 6
            or not all(item['ok'] for item in report['cases'])
            or report != json.loads((ROOT / 'results/comparison.json').read_text('utf8'))):
        raise ValueError('请先为当前模型完成六组 MindSpore 验证。')
    notebook = (ROOT / NB).read_bytes()
    if ((WEB / NB).read_bytes() != notebook
            or base64.b64encode(notebook) not in (WEB / 'notebook.js').read_bytes()):
        raise ValueError('请运行 make_notebook.py 同步 Notebook。')
    files = ['.github/workflows/transformer-lab.yml', '.gitignore', NB, 'README.md',
             'requirements.txt', 'notebooks/transformer_ZeroToDone.ipynb',
             'compare.py', 'lab.py', 'make_notebook.py', 'package_lab.py', 'prepare.py',
             'transformer.py', 'tests/check.js', 'tests/ui.js', 'tests/run_local.py',
             'results/inputs.npz', 'results/transformer.pth']
    files += ['results/' + name + '.json' for name in
              ['config', 'evaluation', 'failures', 'loss', 'trace', 'parity', 'reference', 'comparison']]
    files += ['web/' + name for name in ASSETS]
    html = single_page()
    archive(ROOT / 'web.zip', WEB, ASSETS)
    archive(ROOT.parent / 'TransformerLab-public.zip', ROOT, files)
    if (ROOT / 'results/local.ipynb').is_file():
        files.append('results/local.ipynb')
    archive(ROOT.parent / 'TransformerLab.zip', ROOT, files, 'TransformerLab/')
    (ROOT.parent / 'TransformerLab.html').write_text(html, 'utf8')


if __name__ == '__main__':
    main()
