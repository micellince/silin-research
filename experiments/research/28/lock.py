from lab import *
files=['PLAN.md','corpus.py','corpus.json','lab.py','network.py','lock.py','score.py']
def make():
    lock={s:digest(ROOT/s) for s in files}
    if (OUT/'lock.json').exists():
        if json.loads((OUT/'lock.json').read_text())!=lock:
            raise ValueError('Experiment files changed. Keep this result and rerun separately.')
    else: save('lock.json',lock)
    return lock
if __name__=='__main__':print(make())
