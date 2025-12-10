
Create/activate environment
===================================

conda create -n bio -c conda-forge dateparser joblib jupyter marimo matplotlib numpy pandas python scipy typst
conda activate bio



Run notebook
===================================

marimo edit agent.py



Compile PDF
===================================

typst watch scratch.typ scratch.pdf


