"""无本地 TCP 权限时，使用独立进程内核顺序执行所有单元。"""
from ipykernel.inprocess.manager import InProcessKernelManager
from IPython.utils.capture import capture_output
import nbformat as nb
from nbformat.v4 import new_output
km=InProcessKernelManager()
km.start_kernel()
shell=km.kernel.shell
shell.run_line_magic('matplotlib','inline')
doc=nb.read('ModelArts_Transformer.ipynb',4)
n=0
for cell in doc.cells:
    if cell.cell_type!='code':
        continue
    n+=1
    print(n,cell.source[:36],flush=True)
    with capture_output() as result:
        run=shell.run_cell(cell.source,store_history=True)
    if not run.success:
        print(result.stdout,result.stderr)
        run.raise_error()
    cell.execution_count=n
    if result.stdout:
        cell.outputs.append(new_output('stream',name='stdout',text=result.stdout))
    if result.stderr:
        print(result.stderr)
    for out in result.outputs:
        cell.outputs.append(new_output('display_data',data=out.data,metadata=out.metadata))
nb.write(doc,'results/local.ipynb')
km.shutdown_kernel()
