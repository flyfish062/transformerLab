from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import base64
w=Path('web')
read=lambda f:(w/f).read_text('utf8')
html=read('index.html').replace('<link rel="stylesheet" href="style.css">','<style>'+read('style.css')+'</style>')
for f in ['model.js','comparison.js','engine.js','app.js']:
    html=html.replace(f'<script src="{f}"></script>','<script>'+read(f)+'</script>')
nb='ModelArts_Transformer.ipynb'
html=html.replace('href="'+nb+'" download','href="data:application/octet-stream;base64,'+base64.b64encode((w/nb).read_bytes()).decode()+'" download="'+nb+'"')
Path('../TransformerLab.html').write_text(html,'utf8')
with ZipFile('../TransformerLab.zip','w',ZIP_DEFLATED) as z:
    for pattern in ['*.py','*.ipynb','README.md','requirements.txt','.gitignore','.github/workflows/*.yml','web/*','notebooks/*.ipynb','tests/*.js','tests/*.py','results/*.json','results/*.npz','results/*.pth','results/local.ipynb']:
        for f in Path('.').glob(pattern):
            if f.is_file():
                z.write(f,'TransformerLab/'+f.as_posix())
with ZipFile('../TransformerLab.zip') as z:
    assert z.testzip() is None
    print(len(z.namelist()),'files verified')
