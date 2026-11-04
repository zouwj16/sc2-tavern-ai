"""Apply reviewable text patches to an extracted map or Mod."""
import difflib
import subprocess


def apply(root, changes, patch):
    root=root.resolve()
    lines=[]
    for name,new in changes.items():
        for line in difflib.unified_diff((root/name).read_text('utf8').splitlines(True),new.splitlines(True),
                                        fromfile='a/'+name,tofile='b/'+name):
            lines.append(line if line.endswith('\n') else line+'\n\\ No newline at end of file\n')
    patch.write_text(''.join(lines),encoding='utf8',newline='\n')
    if lines:
        subprocess.run(['git','apply','--unsafe-paths','--directory',root.as_posix(),str(patch.resolve())],check=True)
