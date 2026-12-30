"""Compile unchanged online kernels with a sparse pre-origin observation hook."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
base=Path(__file__).resolve().parent
src=base.parents[1]/'pm8'
with TemporaryDirectory() as d:
    scratch=Path(d)
    for name in ['timing.cpp','lesson.cpp']:
        s=(src/name).read_text()
        key='if(log)sys.save(log+t*n*173);'
        assert s.count(key)==1
        s=s.replace(key,key+'\n        if(marks && marks[t+1]>=0)sys.save(samples+marks[t+1]*n*173);')
        (scratch/name).write_text(s)
    subprocess.run(['clang++','-std=c++17','-O3','-ffp-contract=off','-shared','-fPIC','-I'+str(scratch),'-I'+str(src),
        str(src/'query.cpp'),'-o',str(base/'query.so')],check=True)
