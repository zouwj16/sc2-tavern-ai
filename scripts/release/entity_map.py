"""Build a production entity map and its weight Mod together from existing archives."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.map_policy.entity.deployment import refresh
from scripts.release.mod_naming import mod_filename, name_pair


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(root):
    return {p.relative_to(root).as_posix():sha(p) for p in root.rglob('*') if p.is_file()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('source-map','source-mod','checkpoint','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--name',required=True,help='Map filename, e.g. 星际酒馆v1.3.5.16+AI+8.SC2Map')
    p.add_argument('--mod-version',required=True,help='Public Mod version, e.g. 1.0 or 1.2; use a new version when Mod contents change')
    p.add_argument('--mod-channel',choices=('production','test'),default='production',help='Test uses an independent name and never binds production Mod 188608')
    publication=p.add_mutually_exclusive_group()
    publication.add_argument('--mod-bnet-id',type=int,help='Published dependency ID; new test Mods default to a local file dependency until first publication')
    publication.add_argument('--new-mod-publication',action='store_true',help='Use only the local Mod dependency until this Mod is first published')
    p.add_argument('--hero-evaluations',type=Path,help='Frozen complete development evaluations ending at this checkpoint, for current hero preferences')
    p.add_argument('--symbols',type=Path,help='Map symbol index from the private map development workspace')
    p.add_argument('--difficulty-settings',type=Path,help='Calibrated five-field sampler JSON; patches existing GUI defaults and matching Galaxy globals')
    p.add_argument('--budget',type=int,default=400000)
    p.add_argument('--game',type=Path,help='SC2 installation; when supplied, also run an isolated engine boot check')
    p.add_argument('--window-guard',type=Path,help='Optional prebuilt hidden-client guard for engine check')
    a=p.parse_args()
    if a.mod_channel=='test' and a.mod_bnet_id==188608:
        p.error('Test Mod must use a new publication identity, never production ID 188608')
    if Path(a.name).name!=a.name or not a.name.endswith('.SC2Map'):p.error('--name must be a .SC2Map filename')
    for f in (a.source_map,a.source_mod,a.checkpoint):
        if not f.is_file():p.error('Expected a file: '+str(f))
    if a.hero_evaluations is not None and not a.hero_evaluations.is_file():p.error('Expected hero evaluations file')
    if a.symbols is not None and not a.symbols.is_file():p.error('Expected a map symbol index file')
    if a.difficulty_settings is not None and not a.difficulty_settings.is_file():p.error('Expected difficulty settings file')
    if a.budget<16384:p.error('Budget must fit a worker leaf job')
    try:mod_name=mod_filename(a.mod_version,a.mod_channel)
    except ValueError as error:p.error(str(error))
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
    dev=out/'map-dev.SC2Map';mod=out/'weights-dev.SC2Mod'
    node=shutil.which('node')
    if not node:raise RuntimeError('Node.js is required for the existing MPQ tools')
    def tool(name,*args):
        subprocess.run([node,str(ROOT/'tools'/'mpq'/name),*map(str,args)],check=True,cwd=ROOT)
    tool('mpq-extract.js',a.source_map.resolve(),dev)
    tool('mpq-extract.js',a.source_mod.resolve(),mod)
    before=inventory(dev)
    report=refresh(dev,mod,a.checkpoint.resolve(),mod_name,a.budget,out/'export.json',
                   hero_evaluations=a.hero_evaluations,symbols_path=a.symbols)
    report.update(name_pair(dev,mod,mod_name,dependency_id=a.mod_bnet_id,
                            new_publication=a.new_mod_publication),mod_version=a.mod_version)
    if a.difficulty_settings is not None:
        from scripts.map_policy.entity.difficulty_settings import install
        report['difficulty_settings']=install(dev,json.loads(a.difficulty_settings.read_text('utf8')),out/'difficulty-settings.patch')
    (out/'export.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    # Native GUI nodes remain intact; optional calibration changes literal defaults only.
    after=inventory(dev);changed=sorted(n for n in before if before[n]!=after[n])
    allowed={'SC2NN/V4.galaxy','SC2NN/AIConfig.galaxy','SC2NN/Difficulty.galaxy','DocumentInfo','DocumentHeader'}
    if a.difficulty_settings is not None:allowed.update({'Triggers','MapScript.galaxy'})
    if set(before)!=set(after) or set(changed)-allowed:
        raise ValueError('Unexpected native map changes: '+str(changed))
    # .NET is the editor workflow's independent XML syntax check on Windows.
    xml_paths=[dev/'DocumentInfo',mod/'Base.SC2Data/GameData/SC2NNWeights.xml']
    if a.difficulty_settings is not None:xml_paths.append(dev/'Triggers')
    command='foreach ($p in @('+','.join("'"+str(f).replace("'","''")+"'" for f in xml_paths)+')) { $r=[System.Xml.XmlReader]::Create($p); try { while($r.Read()) {} } finally { $r.Dispose() } }'
    subprocess.run(['pwsh','-NoProfile','-Command',command],check=True)
    verified=[]
    for directory,name,verify_name in ((dev,a.name,'verify-map'),(mod,mod_name,'verify-mod')):
        archive=out/name;verify=out/verify_name
        tool('mpq-pack.js',directory,archive)
        tool('mpq-extract.js',archive,verify)
        if inventory(directory)!=inventory(verify):raise ValueError('Archive round-trip differs: '+name)
        verified.append(dict(file=name,sha256=sha(archive),files=len(inventory(verify))))
        if verify.resolve().parent != out:
            raise ValueError('Verification directory outside release output')
        shutil.rmtree(verify)
    report.update(map=a.name,archives=verified,changed_map_files=changed,xml_syntax_passed=True,
                  archive_round_trip_passed=True,source_map_sha256=sha(a.source_map),
                  source_mod_sha256=sha(a.source_mod),original_preserved=True,
                  engine_boot_passed=False,editor_reload=False,battlenet_uploaded=False)
    (out/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    if a.game:
        installed=a.game/'Mods'/mod_name
        if installed.exists() and sha(installed)!=sha(out/mod_name):raise ValueError('Installed Mod differs: '+str(installed))
        if not installed.exists():shutil.copy2(out/mod_name,installed)
        command=[sys.executable,str(ROOT/'scripts/map_policy/v4/engine_check.py'),'--map',str(out/a.name),
                 '--game',str(a.game),'--output',str(out/'engine-boot'),'--bank-name','SC2NNEntity',
                 '--ready-only','--initialization-timeout','60','--seconds','180']
        if a.window_guard:command+=['--window-guard',str(a.window_guard.resolve())]
        subprocess.run(command,check=True,cwd=ROOT)
        report['engine_boot_passed']=json.loads((out/'engine-boot/engine.json').read_text())['passed']
        (out/'validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(map=str(out/a.name),mod=str(out/mod_name),engine_boot_passed=report['engine_boot_passed']),ensure_ascii=False))


if __name__=='__main__':main()
