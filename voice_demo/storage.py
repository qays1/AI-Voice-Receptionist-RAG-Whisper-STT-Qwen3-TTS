"""Local synthetic profiles. Not production authentication."""
import json
import os
import secrets
from pathlib import Path
from datetime import timedelta
from .dialogue import profile,today,clean_name,seating

ROOT=Path(__file__).resolve().parent
class Store:
    def __init__(self,path=None,*,memory=False):
        self.path=None if memory else Path(path or os.getenv("DEMO_STORE",str(ROOT/"data"/"profiles.json")))
        if self.path is not None and self.path.exists():self.data=json.loads(self.path.read_text(encoding="utf-8"))
        else:
            p=profile("أحمد","male",True);p["visits"]=2;p["turns"]=1
            p["booking"]={"name":"أحمد","date":(today()+timedelta(days=1)).isoformat(),"time":"19:30","guests":4}
            p["history"]=[{"role":"user","content":"بدي أحجز لبكرا لأربع أشخاص عالسبعة ونص باسمي."},{"role":"assistant","content":"تمام، الحجز تأكد."}]
            self.data={"profiles":{"أحمد":p,"ليان":profile("ليان","female",True)},"sessions":{}}
            self.save()
    def save(self):
        if self.path is None:return
        self.path.parent.mkdir(parents=True,exist_ok=True)
        temp=self.path.with_suffix(".tmp")
        temp.write_text(json.dumps(self.data,ensure_ascii=False,indent=2),encoding="utf-8")
        os.chmod(temp,0o600)
        temp.replace(self.path)
    def login(self,name,gender):
        name=clean_name(name)
        if not name:raise ValueError("Name is required")
        key=name.casefold()
        if key not in self.data["profiles"]:self.data["profiles"][key]=profile(name,gender)
        p=self.data["profiles"][key]
        if gender!="unknown":p["gender"]=gender
        # Rotate older tokens for this same demo profile.
        self.data["sessions"]={t:k for t,k in self.data["sessions"].items() if k!=key}
        token=secrets.token_urlsafe(32)
        self.data["sessions"][token]=key;self.save()
        return token,p
    def get(self,token):
        key=self.data["sessions"].get(token)
        return (key,self.data["profiles"][key]) if key is not None else (None,None)
    def logout(self,token):
        self.data["sessions"].pop(token,None);self.save()
    def put(self,key,p):
        self.data["profiles"][key]=p;self.save()
    def public(self,p):
        return {"seating":seating(p["draft"] or p["booking"] or {}), **{k:p[k] for k in ("name","gender","visits","turns","draft","booking","awaiting","history","seed")}}
