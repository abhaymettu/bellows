"""Sixty original maintenance tickets. Only prompt() reaches the model."""

from dataclasses import dataclass
from textwrap import indent


@dataclass(frozen=True)
class Task:
    category: str
    task_id: str
    request: str
    context: str
    signature: str
    starter_body: str
    solution: str
    checks: str

    def definition(self, body):
        return f"def {self.signature}:\n" + indent(body, "    ")

    def compose(self, definition):
        level = "    " if self.signature.partition("(")[2].startswith("self") else ""
        return self.context.strip() + "\n\n" + indent(definition, level) + "\n"

    @property
    def starter(self):
        return self.compose(self.definition(self.starter_body))

    @property
    def gold(self):
        return self.compose(self.definition(self.solution))

    def prompt(self):
        issue = ""
        if self.category == "debug":
            # First check is always a single, self-contained failing assertion.
            issue = (
                "\nReproduced failure\nTraceback (most recent call last):\n"
                '  File "test_edit.py", line 1, in <module>\n    '
                + self.checks.splitlines()[0]
                + "\nAssertionError\n"
            )
        return (
            f"Edit this Python 3 module. {self.request}\n"
            "Use ValueError for requested rejections unless specified otherwise.\n"
            f"\n```python\n{self.starter}```\n"
            f"{issue}\nReturn only the complete replacement for def {self.signature}: "
            "in a single Python code block. Include the def line. Do not repeat the "
            "class, tests, examples, commentary or other functions. Use the standard "
            "library only. Put any new imports inside the function."
        )


TASKS = []


def add(key, request, context, signature, broken, gold, checks):
    TASKS.append(
        Task(
            category,
            key,
            request,
            context,
            signature,
            broken,
            gold.strip(),
            checks.strip(),
        )
    )


category = "bugfix"
add(
    "ledger",
    "Apply (account, delta) events in order. Reject unknown accounts or any temporary overdraft with ValueError. Only after complete success update the existing balances dict and increment version once per nonempty batch. Return sorted touched accounts.",
    """class Ledger:
    def __init__(self):
        self.balances = {'x': 4, 'y': 2}
        self.version = 0

    def total(self):
        return sum(self.balances.values())""",
    "apply(self, events)",
    """for key, delta in events:
    self.balances[key] += delta
    if self.balances[key] < 0:
        raise ValueError
return list(self.balances)""",
    """pending = self.balances.copy()
touched = set()
for key, delta in events:
    if key not in pending or pending[key] + delta < 0:
        raise ValueError(key)
    pending[key] += delta
    touched.add(key)
if touched:
    self.balances.update(pending)
    self.version += 1
return sorted(touched)""",
    """x=Ledger()
original=x.balances
raises(ValueError, x.apply, [('x',1),('y',-3),('y',8)])
assert x.total()==6 and x.version==0
raises(ValueError,x.apply,[('z',2)])
assert x.apply(iter([('y',-1),('x',3),('x',-2)]))==['x','y']
assert original is x.balances and original=={'x':5,'y':1}
assert x.apply([])==[] and x.version==1""",
)

add(
    "escaped_fields",
    "Split a pipe-delimited log row. Double quotes toggle quoted mode and are removed. Backslash escapes the next character inside or outside quotes. Keep empty fields. Reject dangling escapes or unclosed quotes with ValueError.",
    """def export(fields):
    return '|'.join('"' + f.replace(chr(92),chr(92)*2).replace('"', chr(92)+'"') + '"' for f in fields)
""",
    "parse(row)",
    """return [x.strip('"') for x in row.split('|') if x]""",
    """out, buf = [], []
quoted = escaped = False
for ch in row:
    if escaped:
        buf.append(ch)
        escaped = False
    elif ch == chr(92):
        escaped = True
    elif ch == '"':
        quoted = not quoted
    elif ch == '|' and not quoted:
        out.append(''.join(buf))
        buf.clear()
    else:
        buf.append(ch)
if quoted or escaped:
    raise ValueError(row)
return out + [''.join(buf)]""",
    """fields=['x|y','',chr(92),'"','π']
assert parse(export(fields))==fields
assert parse('||')==['','',''] and parse('')==['']
assert parse('x'+chr(92)+'|y|a')==['x|y','a']
raises(ValueError,parse,'a"')
raises(ValueError,parse,chr(92))""",
)

add(
    "money_split",
    "Convert a decimal amount string to cents using ROUND_HALF_UP, then distribute proportionally to nonnegative integer weights. Allocate residual cents by largest remainder, tie by input order. For negatives split the absolute amount then negate. Reject zero total or negative weight.",
    """from decimal import Decimal, ROUND_HALF_UP
def cents(s):
    return int((Decimal(s)*100).quantize(Decimal(1), rounding=ROUND_HALF_UP))""",
    "allocate(amount, weights)",
    "return [round(float(amount)*100*w/sum(weights)) for w in weights]",
    """total = sum(weights)
if not total or any(w < 0 for w in weights):
    raise ValueError
value = cents(amount)
parts = [divmod(abs(value)*w, total) for w in weights]
out = [q for q, _ in parts]
order = sorted(range(len(out)), key=lambda i: -parts[i][1])
for i in order[:abs(value)-sum(out)]:
    out[i] += 1
return [x if value >= 0 else -x for x in out]""",
    """assert allocate('1.005',[1,1,1])==[34,34,33]
assert allocate('-0.025',[0,2,2])==[0,-2,-1]
assert allocate('0.05',[3,1])==[4,1]
raises(ValueError,allocate,'1',[0,0])
raises(ValueError,allocate,'2',[2,-1])""",
)

add(
    "daily_buckets",
    "Group (aware datetime, integer value) events by ISO date in the requested IANA timezone. Reject naive datetimes. Return sorted (date string, sum, count) tuples, preserving zero sums and repeated local hours.",
    """from zoneinfo import ZoneInfo
from datetime import datetime
def parse(s):
    return datetime.fromisoformat(s)""",
    "daily(events, zone)",
    """totals = {}
for t,v in events:
    key = t.date().isoformat()
    totals[key] = totals.get(key, 0)+v
return sorted(totals.items())""",
    """tz = ZoneInfo(zone)
groups = {}
for stamp, value in events:
    if stamp.utcoffset() is None:
        raise ValueError('naive')
    key = stamp.astimezone(tz).date().isoformat()
    total, count = groups.get(key, (0, 0))
    groups[key] = total + value, count + 1
return [(day, *groups[day]) for day in sorted(groups)]""",
    """events=[(parse('2024-11-03T06:30+00:00'),2),(parse('2024-11-03T05:30+00:00'),-2),(parse('2024-11-03T01:00+00:00'),7)]
assert daily(events,'America/New_York')==[('2024-11-02',7,1),('2024-11-03',0,2)]
assert daily([], 'UTC')==[]
raises(ValueError,daily,[(parse('2020-01-01'),2)],'UTC')""",
)

add(
    "page_cursor",
    "Page unordered (timestamp, id, payload) records by ascending (timestamp,id), strictly after the optional two-field cursor. Reject limit below one, never mutate input. Return (page, next_cursor) with None when no further items exist.",
    """def key(row):
    return row[:2]

def latest(rows):
    return max(rows,key=key,default=None)""",
    "page(rows, cursor, limit)",
    """rows.sort(key=key)
data=[r for r in rows if not cursor or r[0]>=cursor[0]][:limit]
return data, key(data[-1])""",
    """if limit < 1:
    raise ValueError(limit)
ordered = sorted(rows, key=key)
remaining = [row for row in ordered if cursor is None or key(row) > cursor]
result = remaining[:limit]
following = None
if len(remaining) > limit:
    following = key(result[-1])
return result, following""",
    """a=[(2,'b',0),(1,'b',1),(1,'a',2)]
assert page(a,None,1)==([a[2]],(1,'a'))
assert page(a,(1,'a'),2)==([a[1],a[0]],None)
assert a[0][0]==2
assert page([],None,3)==([],None)
raises(ValueError,page,a,None,0)""",
)

add(
    "frame_reader",
    "Consume a stream of bytes containing two-byte big-endian lengths followed by payloads. Return all complete payloads, including empty ones. Keep an incomplete suffix including its header for later calls. If a length exceeds limit clear all buffered bytes and raise ValueError.",
    """class Frames:
    def __init__(self, limit=8):
        self.limit = limit
        self.buf = bytearray()
    def reset(self):
        self.buf.clear()""",
    "feed(self, chunk)",
    """self.buf.extend(chunk)
size=int.from_bytes(self.buf[:2], 'big')
out=bytes(self.buf[2:2+size])
self.reset()
return [out]""",
    """self.buf.extend(chunk)
out = []
while len(self.buf) >= 2:
    size = int.from_bytes(self.buf[:2], 'big')
    if size > self.limit:
        self.reset()
        raise ValueError(size)
    if len(self.buf) < size + 2:
        break
    out.append(bytes(self.buf[2:2+size]))
    del self.buf[:2+size]
return out""",
    """f=Frames()
assert f.feed(bytes([0]))==[]
assert f.feed(bytes([2,65]))==[]
assert f.feed(bytes([66,0,0,0,1,67]))==[b'AB',b'',b'C']
raises(ValueError,f.feed,bytes([0,9]))
assert not f.buf and f.feed(b'')==[]""",
)

add(
    "discounts",
    "Sequentially apply integer percentage coupons (code, percent) to cents. Honor only first occurrence per case-insensitive code. Round each discount to nearest cent half up. Reject negative price or percent outside 0..100. Return (price, list of original applied codes).",
    """def normalize(code):
    return code.casefold()
def display(cents):
    return f'{cents/100:.2f}'""",
    "checkout(price, coupons)",
    "return round(price*(100-sum(p for _,p in coupons))/100), []",
    """if price < 0:
    raise ValueError(price)
seen, used = set(), []
for code, pct in coupons:
    if not 0 <= pct <= 100:
        raise ValueError(pct)
    key = normalize(code)
    if key in seen:
        continue
    price -= (price*pct+50)//100
    seen.add(key)
    used.append(code)
return price, used""",
    """assert checkout(105,[('A',10),('a',10),('B',50)])==(47,['A','B'])
assert checkout(1,[('z',50)])==(0,['z'])
assert checkout(7,[])==(7,[])
raises(ValueError,checkout,-1,[])
raises(ValueError,checkout,3,[('A',101)])""",
)

add(
    "reservations",
    "Book a nonempty half-open interval by ID. Allow touching endpoints. Rebooking the same ID replaces its interval. On conflict return False and keep the existing reservation unchanged. Return True on success, ValueError for invalid intervals.",
    """class Room:
    def __init__(self):
        self.slots = {}
    def cancel(self, key):
        return self.slots.pop(key, None)""",
    "book(self, key, start, end)",
    """self.cancel(key)
if any(start <= b and a <= end for a,b in self.slots.values()):
    return False
self.slots[key] = start,end
return True""",
    """if start >= end:
    raise ValueError('empty reservation')
for other, (left, right) in self.slots.items():
    if other == key:
        continue
    if max(start, left) < min(end, right):
        return False
self.slots[key] = (start, end)
return True""",
    """r=Room()
assert r.book('a',1,4) and r.book('b',4,5)
assert r.book('b',4,8)
assert not r.book('a',2,6) and r.slots['a']==(1,4)
raises(ValueError,r.book,'a',2,2)
assert r.cancel('a')==(1,4)""",
)

add(
    "aliases",
    "Resolve a name through aliases until a terminal name. Detect cycles with ValueError before changing any aliases. On success compress exactly the traversed links to point at the terminal. Unknown names resolve to themselves.",
    """class Names:
    def __init__(self, edges):
        self.edges = dict(edges)
    def link(self,a,b):
        self.edges[a] = b""",
    "resolve(self, name)",
    """target = self.edges.get(name,name)
return self.edges.get(target,target)""",
    """path = []
seen = set()
while name in self.edges:
    if name in seen:
        raise ValueError('cycle')
    seen.add(name)
    path.append(name)
    name = self.edges[name]
for alias in path:
    self.link(alias, name)
return name""",
    """a=Names(zip('abcd','bcde'))
assert a.resolve('a')=='e' and set(a.edges.values())=={'e'}
assert a.resolve('new')=='new' and 'new' not in a.edges
b=Names({'x':'y','y':'x'})
raises(ValueError,b.resolve,'x')
assert b.edges=={'x':'y','y':'x'}""",
)

add(
    "tree_merge",
    "Recursively merge nested dictionaries without sharing mutable values with either input. None in the patch deletes a key. A dict patch on a scalar starts from empty. Other values including lists replace wholesale.",
    """from copy import deepcopy
def fresh():
    return {'opts': {'paths': []}}""",
    "merge(base, patch)",
    """out = dict(base)
out.update(patch)
return out""",
    """result = deepcopy(base)
for key, value in patch.items():
    if value is None:
        result.pop(key, None)
    elif isinstance(value, dict):
        old = result.get(key)
        result[key] = merge(old if isinstance(old, dict) else {}, value)
    else:
        result[key] = deepcopy(value)
return result""",
    """b=fresh()
p={'opts':{'extra':[1]},'x':None}
r=merge(b,p)
assert r=={'opts':{'paths':[],'extra':[1]}}
r['opts']['paths'].append(2)
r['opts']['extra'].clear()
assert b==fresh() and p['opts']['extra']==[1]
assert merge({'x':1},{'x':{'y':None}})=={'x':{}}""",
)

add(
    "debounce",
    "Given unsorted (time,key,value) events, retain the last event of each per-key burst. Consecutive gaps <= wait are the same burst. Stable chronological output using original index for ties. Reject a negative wait.",
    """def timestamps(events):
    return [x[0] for x in events]""",
    "coalesce(events, wait)",
    "return list({k:(t,k,v) for t,k,v in events}.values())",
    """if wait < 0:
    raise ValueError(wait)
pending, done = {}, []
for i, event in sorted(enumerate(events),key=lambda pair: pair[1][0]):
    time, key, _ = event
    if key in pending and time - pending[key][0] > wait:
        done.append(pending[key])
    pending[key] = (time, i, event)
return [row for _, _, row in sorted(done + list(pending.values()))]""",
    """e=[(7,'a',4),(2,'b',2),(0,'a',0),(2,'a',1),(4,'a',3)]
assert coalesce(e,2)==[e[1],e[4],e[0]]
assert coalesce(e,0)==[e[2],e[1],e[3],e[4],e[0]]
assert coalesce([],1)==[]
raises(ValueError,coalesce,[],-1)""",
)

add(
    "paths",
    "Normalize POSIX archive names relative to a nonempty base path. Ignore repeated separators and dot, allow .. to undo only components from name. Reject absolute names or escape above base. Return the base unchanged for an empty result.",
    """def pieces(name):
    return [part for part in name.split('/') if part not in ('','.')]""",
    "join(base, name)",
    """return base + '/' + '/'.join(pieces(name))""",
    """if name.startswith('/'):
    raise ValueError(name)
stack = []
for part in pieces(name):
    if part == '..':
        if not stack:
            raise ValueError(name)
        stack.pop()
    else:
        stack.append(part)
if not stack:
    return base
return base.rstrip('/') + '/' + '/'.join(stack)""",
    """assert join('/tmp/','a//./b/../c')=='/tmp/a/c'
assert join('out','x/..')=='out'
assert join('out','...')=='out/...'
raises(ValueError,join,'out','a/../../q')
raises(ValueError,join,'root','/absolute')""",
)

add(
    "utf8_chunks",
    "Split text into the fewest UTF-8 chunks of at most budget bytes, greedily without splitting a character. Return strings. Reject nonpositive budgets or characters exceeding the budget.",
    """def encoded_len(text):
    return len(text.encode('utf8'))""",
    "chunk(text, budget)",
    "return [text[i:i+budget] for i in range(0,len(text),budget)]",
    """if budget <= 0:
    raise ValueError(budget)
chunks, current, used = [], [], 0
for char in text:
    size = encoded_len(char)
    if size > budget:
        raise ValueError(char)
    if used + size > budget:
        chunks.append(''.join(current))
        current, used = [], 0
    current.append(char)
    used += size
if current:
    chunks.append(''.join(current))
return chunks""",
    """assert chunk('aé😀z',4)==['aé','😀','z']
assert chunk('ééa',4)==['éé','a']
assert chunk('',2)==[]
raises(ValueError,chunk,'😀',3)
raises(ValueError,chunk,'',0)""",
)

add(
    "checkpoint",
    "Flush queued (id,payload) entries in order using send(id,payload). Skip IDs already acknowledged, including earlier items in this flush. On an exception leave only the failed item and remaining tail for retry and propagate. Return count of newly acknowledged IDs.",
    """class Outbox:
    def __init__(self, entries):
        self.queue = list(entries)
        self.sent = set()
    def pending(self):
        return len(self.queue)""",
    "flush(self, send)",
    """while self.queue:
    send(*self.queue.pop(0))
return len(self.sent)""",
    """count = 0
while self.queue:
    key, payload = self.queue[0]
    if key not in self.sent:
        send(key, payload)
        self.sent.add(key)
        count += 1
    self.queue.pop(0)
return count""",
    """box=Outbox([(1,'a'),(1,'b'),(2,'c'),(3,'d')])
log=[]
def flaky(k,v):
    if k==2:
        raise RuntimeError
    log.append(v)
raises(RuntimeError,box.flush,flaky)
assert log==['a'] and box.pending()==2
assert box.flush(lambda k,v:log.append(v))==2
assert log==['a','c','d'] and box.flush(flaky)==0""",
)

add(
    "dedup_rows",
    "Collapse records by casefolded, whitespace-trimmed email. Ignore blank addresses. Choose latest integer timestamp, keep earlier input on ties, return shallow copies in order of first valid appearance, with normalized email.",
    """def email(row):
    return row.get('email','').strip().casefold()""",
    "deduplicate(rows)",
    "return list({r['email']:r for r in rows}.values())",
    """winners = {}
for row in rows:
    key = email(row)
    if not key:
        continue
    if key in winners and winners[key]['time'] >= row['time']:
        continue
    result = row.copy()
    result['email'] = key
    winners[key] = result
return list(winners.values())""",
    """rows=[{'email':' A','time':1},{'email':'B','time':3},{'email':'a ','time':2},{'email':'a','time':2,'x':0},{}]
r=deduplicate(rows)
assert r==[{'email':'a','time':2},{'email':'b','time':3}]
r[0]['time']=9
assert rows[2]['time']==2 and rows[2]['email']=='a '
assert deduplicate([])==[]""",
)

category = "feature"


def feature(key, request, context, signature, gold, checks):
    add(key, request, context, signature, "raise NotImplementedError", gold, checks)


feature(
    "ttl_lru",
    "Implement put. Purge expired entries first (deadline <= now). Positive ttl inserts or refreshes as most recent, otherwise remove the key. Evict least recently used until within capacity. Return capacity-evicted keys only, in eviction order.",
    """from collections import OrderedDict
class Cache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.data = OrderedDict()
    def get(self, key):
        self.data.move_to_end(key)
        return self.data[key][0]""",
    "put(self, key, value, now, ttl)",
    """for k, (_, deadline) in list(self.data.items()):
    if deadline <= now:
        del self.data[k]
self.data.pop(key, None)
if ttl > 0:
    self.data[key] = (value, now + ttl)
evicted = []
while len(self.data) > self.capacity:
    evicted.append(self.data.popitem(last=False)[0])
return evicted""",
    """c=Cache(2)
assert c.put('a',1,0,7)==[]
c.put('b',2,1,6)
assert c.get('a')==1 and c.put('c',3,2,10)==['b']
assert c.put('d',4,7,2)==[]
assert list(c.data)==['c','d']
c.put('d',0,7,0)
assert list(c.data)==['c']
assert Cache(0).put(1,2,3,4)==[1]""",
)

feature(
    "interval_cut",
    "Remove [start,end) from sorted disjoint half-open integer ranges. Store the remaining nonempty ranges in order. Return total length removed. Equal endpoints are a no-op. Reject reversed endpoints.",
    """class Coverage:
    def __init__(self, spans):
        self.spans = list(spans)
    def length(self):
        return sum(b-a for a,b in self.spans)""",
    "remove(self, start, end)",
    """if start > end:
    raise ValueError
if start == end:
    return 0
old = self.length()
result = []
for a, b in self.spans:
    if b <= start or a >= end:
        result.append((a,b))
    else:
        if a < start:
            result.append((a,start))
        if b > end:
            result.append((end,b))
self.spans = result
return old-self.length()""",
    """c=Coverage([(0,8),(10,20)])
assert c.remove(2,4)==2 and c.spans==[(0,2),(4,8),(10,20)]
assert c.remove(5,15)==8 and c.spans==[(0,2),(4,5),(15,20)]
assert c.remove(1,1)==0 and c.length()==8
raises(ValueError,c.remove,4,2)""",
)

feature(
    "rpn",
    "Evaluate whitespace-separated signed integer literals, variable names and binary + - * // in postfix order. Reject unknown names, stack underflow or leftover operands with ValueError. Preserve floor division and propagate division by zero.",
    """class Calculator:
    def __init__(self, env):
        self.env = env.copy()
    def bind(self, name, value):
        self.env[name] = value""",
    "evaluate(self, expression)",
    """import operator
ops={'+':operator.add,'-':operator.sub,'*':operator.mul,'//':operator.floordiv}
stack=[]
for token in expression.split():
    if token in ops:
        if len(stack)<2:
            raise ValueError(token)
        right=stack.pop()
        stack.append(ops[token](stack.pop(),right))
    elif token in self.env:
        stack.append(self.env[token])
    else:
        stack.append(int(token))
if len(stack)!=1:
    raise ValueError
return stack[0]""",
    """c=Calculator({'x':5})
assert c.evaluate('x 2 - -3 * 2 //')==-5
assert c.evaluate('1 x +')==6
for bad in ['', '2 3','unknown','1 +']:
    raises(ValueError,c.evaluate,bad)
raises(ZeroDivisionError,c.evaluate,'2 0 //')""",
)

feature(
    "patch",
    "Apply simultaneous (start,end,replacement) edits using original half-open offsets. Sort by start, stable on ties. Reject invalid bounds or an edit starting before the previous end with ValueError. Preserve history on failure. Push the old text once per successful nonempty batch. Return new text.",
    """class Document:
    def __init__(self, text):
        self.text, self.history = text, []
    def undo(self):
        self.text = self.history.pop()""",
    "patch(self, edits)",
    """at = 0
out = []
for start, end, chunk in sorted(edits,key=lambda edit:edit[0]):
    if not at <= start <= end <= len(self.text):
        raise ValueError
    out.extend([self.text[at:start], chunk])
    at = end
if out:
    self.history.append(self.text)
    self.text = ''.join(out) + self.text[at:]
return self.text""",
    """d=Document('abcde')
assert d.patch([(3,5,'!'),(1,2,'XX')])=='aXXc!'
d.undo()
assert d.patch([(0,0,'A'),(0,0,'B')])=='ABabcde'
raises(ValueError,d.patch,[(0,4,''),(3,5,'')])
assert d.patch([])=='ABabcde' and len(d.history)==1
raises(ValueError,d.patch,[(-1,1,'x')])""",
)

feature(
    "ready_wave",
    "Return sorted parallel execution waves for remaining jobs. Mapping keys are jobs and values are sets of dependencies. Completed external jobs are allowed. Unknown dependencies raise KeyError, cycles raise ValueError. Do not mutate scheduler state.",
    """class Build:
    def __init__(self, needs):
        self.needs = needs
        self.done = set()
    def finish(self, job):
        self.done.add(job)""",
    "waves(self)",
    """done = self.done.copy()
todo = set(self.needs) - done
for job in todo:
    unknown = self.needs[job] - done - todo
    if unknown:
        raise KeyError(min(unknown))
out = []
while todo:
    wave = sorted(j for j in todo if self.needs[j] <= done)
    if not wave:
        raise ValueError('cycle')
    out.append(wave)
    done.update(wave)
    todo.difference_update(wave)
return out""",
    """b=Build({'x':{'a','z'},'a':set(),'z':{'ext'}})
raises(KeyError,b.waves)
b.finish('ext')
assert b.waves()==[['a','z'],['x']] and b.done=={'ext'}
raises(ValueError,Build({'a':{'b'},'b':{'a'}}).waves)
assert Build({}).waves()==[]""",
)

feature(
    "limiter",
    "Allow up to limit accepted requests per key in (now-span,now]. Reject decreasing times per key with ValueError, including after rejected calls. Prune old timestamps, append accepted calls only. Return (allowed, wait_until_retry_in_seconds) with zero wait on success.",
    """class Limit:
    def __init__(self, limit, span):
        self.limit, self.span = limit, span
        self.history, self.last = {}, {}
    def clear(self):
        self.history.clear()
        self.last.clear()""",
    "request(self, key, now)",
    """if key in self.last and now < self.last[key]:
    raise ValueError
self.last[key] = now
recent = [t for t in self.history.get(key,[]) if t > now-self.span]
self.history[key] = recent
if len(recent) >= self.limit:
    return False, recent[0]+self.span-now
recent.append(now)
return True, 0""",
    """r=Limit(2,10)
assert r.request('a',1)==(True,0) and r.request('a',2)==(True,0)
assert r.request('a',4)==(False,7)
raises(ValueError,r.request,'a',3)
assert r.request('b',0)==(True,0)
assert r.request('a',11)==(True,0)
assert r.history['a']==[2,11]""",
)

feature(
    "query",
    "Select rows matching all (field,op,value) tests. Ops are eq, ne, lt and in (field value in provided collection). Missing fields and TypeError comparisons never match. Reject invalid ops even on an empty store. Return shallow copies in insertion order.",
    """class Table:
    def __init__(self, rows):
        self.rows = list(rows)
    def insert(self, row):
        self.rows.append(row)""",
    "select(self, tests)",
    """import operator
ops={'eq':operator.eq,'ne':operator.ne,'lt':operator.lt,'in':lambda x,y:x in y}
tests=list(tests)
if any(op not in ops for _,op,_ in tests):
    raise ValueError
out=[]
for row in self.rows:
    try:
        if all(k in row and ops[op](row[k],v) for k,op,v in tests):
            out.append(row.copy())
    except TypeError:
        continue
return out""",
    """t=Table([{'x':1},{'x':3},{'x':None},{}])
a=t.select([('x','lt',3),('x','in',[1,2])])
assert a==[{'x':1}]
a[0]['x']=8
assert t.rows[0]['x']==1 and len(t.select([]))==4
assert t.select([('x','ne',1)])==[{'x':3},{'x':None}]
raises(ValueError,Table([]).select,[('a','bad',2)])""",
)

feature(
    "retry_queue",
    "Return up to count due jobs in (deadline, insertion sequence) order, discarding cancelled and outdated heap entries. Only the most recently scheduled sequence per job can run. Keep future jobs queued. Reject negative count.",
    """import heapq
class Queue:
    def __init__(self):
        self.heap, self.live, self.seq = [], {}, 0
    def schedule(self, job, due):
        self.seq += 1
        self.live[job] = self.seq
        heapq.heappush(self.heap, (due, self.seq, job))""",
    "drain(self, now, count)",
    """if count < 0:
    raise ValueError
out=[]
while len(out)<count and self.heap and self.heap[0][0]<=now:
    _, seq, job=heapq.heappop(self.heap)
    if self.live.get(job)!=seq:
        continue
    del self.live[job]
    out.append(job)
return out""",
    """q=Queue()
for j,t in [('a',1),('b',2),('a',5),('x',2),('c',2)]:
    q.schedule(j,t)
del q.live['x']
assert q.drain(2,1)==['b']
assert q.drain(4,3)==['c']
assert q.drain(5,0)==[] and q.drain(5,2)==['a']
raises(ValueError,q.drain,8,-1)""",
)

feature(
    "batch_rename",
    "Atomically rename keys in a single simultaneous mapping allowing swaps and chains. Reject missing sources with KeyError, duplicate destinations or overwriting untouched keys with ValueError. Retain dict identity and return the number of changed names.",
    """class Registry:
    def __init__(self, values):
        self.values = dict(values)
    def get(self,name):
        return self.values[name]""",
    "rename(self, mapping)",
    """for name in mapping:
    if name not in self.values:
        raise KeyError(name)
destinations=set(mapping.values())
if len(destinations)!=len(mapping) or destinations & (self.values.keys()-mapping.keys()):
    raise ValueError
new={mapping.get(key,key):value for key,value in self.values.items()}
self.values.clear()
self.values.update(new)
return sum(a!=b for a,b in mapping.items())""",
    """r=Registry({'a':1,'b':2,'z':3})
v=r.values
assert r.rename({'a':'b','b':'a','z':'z'})==2
assert v=={'a':2,'b':1,'z':3} and v is r.values
raises(ValueError,r.rename,{'a':'z'})
raises(ValueError,r.rename,{'a':'x','b':'x'})
raises(KeyError,r.rename,{'x':'y'})
assert r.get('a')==2""",
)

feature(
    "ring_read",
    "Read up to limit events with sequence greater than cursor. Return (list of payloads, next cursor, number already lost since cursor due to bounded retention). When none returned advance only across lost events. Reject negative limits.",
    """from collections import deque
class Ring:
    def __init__(self, size):
        self.buf = deque(maxlen=size)
        self.seq = 0
    def add(self,x):
        self.seq += 1
        self.buf.append((self.seq,x))""",
    "read(self, cursor, limit)",
    """if limit < 0:
    raise ValueError
floor = self.seq-len(self.buf)
lost = max(0, floor-cursor)
available = [(k,v) for k,v in self.buf if k>cursor][:limit]
next_cursor = available[-1][0] if available else cursor+lost
return [v for _,v in available], next_cursor, lost""",
    """r=Ring(2)
for c in 'abcd':
    r.add(c)
assert r.read(0,1)==(['c'],3,2)
assert r.read(3,2)==(['d'],4,0)
assert r.read(0,0)==([],2,2)
assert r.read(8,1)==([],8,0)
raises(ValueError,r.read,1,-1)""",
)

feature(
    "diff_map",
    "Produce deterministic config changes as sorted (path_tuple, old, new) triples for leaf values. Recurse only if both nodes are dicts. Report a missing subtree as one change. Use MISSING to distinguish absent from None. No mutation.",
    """MISSING = object()
class Settings:
    def __init__(self, data):
        self.data = data
    def lookup(self, key):
        return self.data.get(key, MISSING)""",
    "diff(self, target)",
    """result=[]
def visit(a,b,path):
    if isinstance(a,dict) and isinstance(b,dict):
        for key in sorted(a.keys() | b.keys()):
            visit(a.get(key,MISSING),b.get(key,MISSING),path+(key,))
    elif a!=b:
        result.append((path,a,b))
visit(self.data,target,())
return result""",
    """s=Settings({'a':{'b':1},'c':None,'d':[1]})
assert s.diff({'a':{'b':2},'d':[1],'x':{'y':1}})==[(('a','b'),1,2),(('c',),None,MISSING),(('x',),MISSING,{'y':1})]
assert s.diff(s.data)==[]
assert s.lookup('a')=={'b':1}""",
)

feature(
    "undo_stack",
    "Undo exactly n edits without partial changes on invalid n. Each undone current value goes to future for redo. Return the restored value. Reject non-integers (including bool), negative n or insufficient history with ValueError. Preserve past and future list objects.",
    """class History:
    def __init__(self, value):
        self.past, self.future, self.value = [], [], value
    def edit(self,v):
        self.past.append(self.value)
        self.future.clear()
        self.value=v
    def redo(self):
        self.past.append(self.value)
        self.value=self.future.pop()""",
    "undo(self, n)",
    """if type(n) is not int or n < 0 or n > len(self.past):
    raise ValueError('insufficient history')
for _ in range(n):
    self.future.append(self.value)
    self.value = self.past.pop()
return self.value""",
    """h=History(1)
for n in range(2,6):
    h.edit(n)
p,f=h.past,h.future
assert h.undo(3)==2 and f==[5,4,3] and p==[1]
raises(ValueError,h.undo,2)
raises(ValueError,h.undo,-1)
raises(ValueError,h.undo,True)
raises(ValueError,h.undo,0.5)
h.redo()
assert h.undo(0)==3 and h.future is f and h.past is p""",
)

feature(
    "index_search",
    "Search for documents containing every distinct casefolded term. Rank by descending total frequency of distinct search terms, break ties by ascending id. Blank queries return empty. Return at most limit IDs and reject negative limits.",
    """from collections import Counter
class Search:
    def __init__(self):
        self.index={}
    def put(self, key, text):
        self.index[key]=Counter(text.casefold().split())""",
    "find(self, query, limit)",
    """if limit < 0:
    raise ValueError
terms=set(query.casefold().split())
if not terms:
    return []
ranked=[]
for key, counts in self.index.items():
    if terms <= counts.keys():
        ranked.append((-sum(counts[t] for t in terms),key))
return [key for _,key in sorted(ranked)[:limit]]""",
    """s=Search()
for i,text in [(3,'A b a'),(2,'a b B'),(1,'b'),(0,'a b')]:
    s.put(i,text)
assert s.find('a A B',2)==[2,3]
assert s.find('b',4)==[2,0,1,3]
assert s.find('  ',2)==[] and s.find('c',1)==[]
raises(ValueError,s.find,'b',-1)""",
)

feature(
    "batch_pack",
    "Group ordered items into greedy batches under both positive limits for count and total cost. Cost is item[1]. Reject negative costs or any item over budget. Return a list of lists. No empty batches.",
    """class Planner:
    def __init__(self, limit, budget):
        self.limit, self.budget = limit, budget
    def cost(self, item):
        return item[1]""",
    "plan(self, items)",
    """if self.limit <= 0 or self.budget <= 0:
    raise ValueError
out, current, total = [], [], 0
for item in items:
    cost = self.cost(item)
    if not 0 <= cost <= self.budget:
        raise ValueError
    if len(current)==self.limit or total+cost>self.budget:
        out.append(current)
        current, total = [], 0
    current.append(item)
    total += cost
return out + ([current] if current else [])""",
    """p=Planner(2,5)
a=[('a',5),('b',0),('c',3),('d',3)]
assert p.plan(iter(a))==[a[:2],[a[2]],[a[3]]]
assert p.plan([])==[]
raises(ValueError,p.plan,[('x',6)])
raises(ValueError,Planner(0,1).plan,[])""",
)

feature(
    "route_match",
    "Match slash-separated paths against registered patterns. Ignore leading and trailing slashes. Colon-prefixed segments capture one nonempty segment. Return (handler, captures) for the match with most literal segments, breaking ties by registration order. Return (None,{}) on miss.",
    """class Router:
    def __init__(self):
        self.routes = []
    def register(self, pattern, handler):
        self.routes.append((pattern,handler))""",
    "resolve(self, path)",
    """parts=path.strip('/').split('/')
best, result = -1, (None,{})
for pattern, handler in self.routes:
    keys=pattern.strip('/').split('/')
    if len(keys)!=len(parts):
        continue
    params={}
    for key,part in zip(keys,parts):
        if key.startswith(':') and part:
            params[key[1:]]=part
        elif key!=part:
            break
    else:
        score=len(parts)-len(params)
        if score>best:
            best,result=score,(handler,params)
return result""",
    """r=Router()
r.register('/:x/:y','generic')
r.register('/a/:b','item')
r.register('/a/:z','late')
r.register('/a/edit','editor')
assert r.resolve('/a/edit')==('editor',{})
assert r.resolve('a/c/')==('item',{'b':'c'})
assert r.resolve('/x/y/')==('generic',{'x':'x','y':'y'})
assert r.resolve('x')==(None,{})
assert r.resolve('/a//b')==(None,{})""",
)

category = "algorithm"
feature(
    "shortest",
    "Return (cost, path_list) for a minimum-cost directed route, or (None,[]) if unreachable. Nonnegative weights, string nodes. Break cost ties by fewer edges then lexicographic path. Handle zero-cost cycles.",
    """import heapq
class Graph:
    def __init__(self, edges):
        self.edges={}
        for a,b,w in edges:
            self.edges.setdefault(a,[]).append((b,w))""",
    "route(self, start, target)",
    """todo=[(0,0,[start])]
seen=set()
while todo:
    cost, length, path = heapq.heappop(todo)
    node=path[-1]
    if node in seen:
        continue
    if node==target:
        return cost, path
    seen.add(node)
    for nxt, weight in self.edges.get(node,[]):
        heapq.heappush(todo,(cost+weight,length+1,path+[nxt]))
return None, []""",
    """g=Graph([('a','c',1),('a','b',1),('c','d',2),('b','d',2),('b','a',0),('a','z',3),('b','z',2)])
assert g.route('a','d')==(3,['a','b','d'])
assert g.route('a','z')==(3,['a','z'])
assert g.route('d','a')==(None,[])
assert g.route('x','x')==(0,['x'])""",
)

feature(
    "trie_delete",
    "Remove one occurrence of a word, returning False if absent. True on success. Remove exhausted counts and prune only now-empty ancestors. Empty strings and shared prefixes are legal.",
    """class Trie:
    def __init__(self):
        self.root={}
    def add(self, word):
        node=self.root
        for ch in word:
            node=node.setdefault(ch,{})
        node[None]=node.get(None,0)+1""",
    "discard(self, word)",
    """path=[]
node=self.root
for ch in word:
    if ch not in node:
        return False
    path.append((node,ch))
    node=node[ch]
if None not in node:
    return False
node[None]-=1
if not node[None]:
    del node[None]
for parent,ch in reversed(path):
    if parent[ch]:
        break
    del parent[ch]
return True""",
    """t=Trie()
for w in ['a','ab','ab','']:
    t.add(w)
assert not t.discard('b') and t.discard('ab')
assert t.root['a']['b'][None]==1
assert t.discard('a') and not t.discard('a')
assert t.discard('ab') and t.root=={None:1}
assert t.discard('') and t.root=={}""",
)

feature(
    "median",
    "Add a number to the rolling window. Maintain FIFO and sorted lists of the last size numbers, including duplicates. Return current median even before the window fills. Use binary search for sorted insertion and removal. Reject size below one.",
    """import bisect
from collections import deque
class Median:
    def __init__(self,size):
        self.size=size
        self.fifo=deque()
        self.ordered=[]""",
    "push(self, value)",
    """if self.size < 1:
    raise ValueError
self.fifo.append(value)
bisect.insort(self.ordered,value)
if len(self.fifo)>self.size:
    old=self.fifo.popleft()
    self.ordered.pop(bisect.bisect_left(self.ordered,old))
n=len(self.ordered)
return (self.ordered[n//2]+self.ordered[(n-1)//2])/2""",
    """m=Median(3)
assert [m.push(x) for x in [5,1,1,8,-2,7]]==[5,3,1,1,1,7]
assert m.ordered==[-2,7,8] and list(m.fifo)==[8,-2,7]
raises(ValueError,Median(0).push,4)""",
)

feature(
    "wildcard",
    "Implement full string wildcard matching. ? consumes exactly one character, * consumes zero or more including newlines. Other characters are literal, including brackets and dots. Use polynomial time without regex or fnmatch.",
    """def matches_any(text, patterns):
    return any(match(text,p) for p in patterns)""",
    "match(text, pattern)",
    """row=[True]+[False]*len(text)
for token in pattern:
    nxt=[row[0] and token=='*']
    for i,char in enumerate(text,1):
        if token=='*':
            nxt.append(row[i] or nxt[-1])
        else:
            nxt.append(row[i-1] and token in ('?',char))
    row=nxt
return row[-1]""",
    """assert match('','***') and not match('','?')
assert match('a.b','?*.*') and not match('x','[x]')
assert match('a'+chr(10)+'b','a*b')
assert not match('a'*70,'*a'*28+'z')
assert matches_any('abc',['z','a?c'])""",
)

feature(
    "components",
    "Given directed edges and a node list, return strongly connected components including isolated vertices. Sort names in each component and sort the resulting lists. Do not mutate the graph.",
    """class Network:
    def __init__(self,nodes,edges):
        self.adj={v:[] for v in nodes}
        for a,b in edges:
            self.adj[a].append(b)""",
    "components(self)",
    """def reach(node):
    seen=set()
    todo=[node]
    while todo:
        v=todo.pop()
        if v not in seen:
            seen.add(v)
            todo.extend(self.adj[v])
    return seen
reachable={v:reach(v) for v in self.adj}
left=set(self.adj)
groups=[]
while left:
    v=min(left)
    group={x for x in reachable[v] if v in reachable[x]}
    groups.append(sorted(group))
    left-=group
return sorted(groups)""",
    """g=Network('abcdef',[('a','b'),('b','a'),('b','c'),('c','d'),('d','c'),('e','e')])
assert g.components()==[['a','b'],['c','d'],['e'],['f']]
assert g.adj['b']==['a','c']
assert Network([],[]).components()==[]""",
)

feature(
    "window_peak",
    "Return the maximum for each complete contiguous window of width k, in order. Linear time with a monotonic deque. Reject k<=0. Support a one-pass iterable.",
    """from collections import deque
def daily_peak(values):
    return peaks(values,24)""",
    "peaks(values, k)",
    """if k<=0:
    raise ValueError
queue=deque()
answer=[]
for i,x in enumerate(values):
    while queue and queue[0][0]<=i-k:
        queue.popleft()
    while queue and queue[-1][1]<=x:
        queue.pop()
    queue.append((i,x))
    if i+1>=k:
        answer.append(queue[0][1])
return answer""",
    """assert peaks(iter([4,4,1,0,9,2,2]),3)==[4,4,9,9,9]
assert peaks([-3,-5],1)==[-3,-5]
assert peaks([],2)==[] and peaks([1],2)==[]
raises(ValueError,peaks,[],0)""",
)

feature(
    "edit_distance",
    "Return restricted Damerau-Levenshtein (optimal string alignment) distance. Insert, delete, replace and transpose two adjacent characters each cost 1. Each substring may be edited only once. Use dynamic programming.",
    """def nearest(word, choices):
    return min(choices,key=lambda other:distance(word,other))""",
    "distance(a, b)",
    """d=[list(range(len(b)+1))]
for i,x in enumerate(a,1):
    row=[i]
    d.append(row)
    for j,y in enumerate(b,1):
        best=min(d[i-1][j]+1,row[-1]+1,d[i-1][j-1]+(x!=y))
        if i>1 and j>1 and x==b[j-2] and y==a[i-2]:
            best=min(best,d[i-2][j-2]+1)
        row.append(best)
return d[-1][-1]""",
    """assert distance('ab','ba')==1 and distance('CA','ABC')==3
assert distance('kitten','sitting')==3
assert distance('','abc')==3 and distance('q','q')==0
assert nearest('form',['foamx','from'])=='from'""",
)

feature(
    "merge_logs",
    "Merge ascending streams of (timestamp,payload) lazily. Tie by stream order then within-stream order. Payloads are not comparable. Yield (timestamp, source_index, payload). Hold at most one lookahead per stream.",
    """import heapq
def take(rows,n):
    from itertools import islice
    return list(islice(rows,n))""",
    "combine(streams)",
    """heap=[]
sources=list(map(iter,streams))
def advance(i):
    pair=next(sources[i],None)
    if pair is not None:
        heapq.heappush(heap,(pair[0],i,pair[1]))
for i in range(len(sources)):
    advance(i)
while heap:
    row=heapq.heappop(heap)
    yield row
    advance(row[1])""",
    """s=[[(1,{}),(1,{'x':1})],[],[(0,'a'),(1,'z')]]
assert list(combine(s))==[(0,2,'a'),(1,0,{}),(1,0,{'x':1}),(1,2,'z')]
assert list(combine([]))==[]
def stream():
    yield 1,'x'
    raise RuntimeError
assert take(combine([stream()]),1)==[(1,0,'x')]""",
)

feature(
    "assign_rooms",
    "Assign the smallest free nonnegative room index to each nonempty interval in chronological order, tie by original index. End equals start allows reuse. Return room IDs in original input order. Reject reversed or empty intervals. Target O(n log n).",
    """import heapq
def room_count(events):
    return max(assign(events),default=-1)+1""",
    "assign(events)",
    """free, busy = [], []
out=[None]*len(events)
created=0
for i in sorted(range(len(events)),key=lambda i:events[i][0]):
    start,end=events[i]
    if start>=end:
        raise ValueError
    while busy and busy[0][0]<=start:
        heapq.heappush(free,heapq.heappop(busy)[1])
    if free:
        room=heapq.heappop(free)
    else:
        room=created
        created+=1
    out[i]=room
    heapq.heappush(busy,(end,room))
return out""",
    """assert assign([(3,5),(0,3),(0,1),(1,4),(5,7)])==[0,0,1,1,0]
assert assign([(1,8),(1,3),(1,2)])==[0,1,2]
assert room_count([])==0
raises(ValueError,assign,[(4,4)])""",
)

feature(
    "union_find",
    "Union two elements, creating singleton sets lazily. Track sizes only at roots, attach smaller tree to larger, break ties by lexicographically smaller root. Return True iff two sets merged. Compress traversed paths.",
    """class Groups:
    def __init__(self):
        self.parent={}
        self.sizes={}
    def find(self,x):
        if self.parent[x]!=x:
            self.parent[x]=self.find(self.parent[x])
        return self.parent[x]""",
    "union(self, a, b)",
    """for x in (a,b):
    if x not in self.parent:
        self.parent[x]=x
        self.sizes[x]=1
a,b=self.find(a),self.find(b)
if a==b:
    return False
if (-self.sizes[a],a) > (-self.sizes[b],b):
    a,b=b,a
self.parent[b]=a
self.sizes[a]+=self.sizes.pop(b)
return True""",
    """g=Groups()
assert g.union('b','a') and g.union('z','y')
assert g.union('y','b') and not g.union('z','b')
assert g.parent['z']=='a' and g.sizes=={'a':4}
assert not g.union('f','f') and g.sizes['f']==1""",
)

feature(
    "longest_run",
    "Find a longest strictly increasing subsequence of integer readings. Return its values, not indices. Break ties by lexicographically smallest sequence of values. Empty input returns []. Use polynomial time.",
    """def score(values):
    return len(increasing(values))""",
    "increasing(values)",
    """best=[]
for i,value in enumerate(values):
    choices=[best[j] for j in range(i) if values[j]<value]
    prefix=min(choices,key=lambda row:(-len(row),row),default=[])
    best.append(prefix+[value])
return min(best,key=lambda row:(-len(row),row),default=[])""",
    """assert increasing([4,1,3,2,6,5])==[1,2,5]
assert increasing([2,2,2])==[2]
assert increasing([])==[] and increasing([3,2,1])==[1]
assert score(list(range(100)))==100""",
)

feature(
    "grid_route",
    "Return length of the shortest orthogonal path from S to T on a rectangular character grid. # cells are blocked, other cells passable. Return None if unreachable. Reject missing or duplicate endpoints with ValueError.",
    """from collections import deque
def positions(grid, target):
    return [(r,c) for r,row in enumerate(grid) for c,ch in enumerate(row) if ch==target]""",
    "walk(grid)",
    """start,=positions(grid,'S')
end,=positions(grid,'T')
queue=deque([(start,0)])
seen={start}
while queue:
    (r,c),steps=queue.popleft()
    if (r,c)==end:
        return steps
    for i,j in ((r-1,c),(r+1,c),(r,c-1),(r,c+1)):
        if 0<=i<len(grid) and 0<=j<len(grid[0]) and grid[i][j]!='#' and (i,j) not in seen:
            seen.add((i,j))
            queue.append(((i,j),steps+1))
return None""",
    """assert walk(['S#T','...'])==4
assert walk(['T.S'])==2 and walk(['S#T']) is None
raises(ValueError,walk,['SS.T'])
raises(ValueError,walk,[])""",
)

feature(
    "min_cover",
    "Return the shortest substring containing at least the required multiplicity of each character in need. Break ties by earliest start. Return empty string when impossible or need is empty. Linear time.",
    """from collections import Counter
def covers(s,need):
    return not (Counter(need)-Counter(s))""",
    "cover(text, need)",
    """if not need:
    return ''
counts=Counter(need)
missing=len(need)
left=0
best=None
for right,ch in enumerate(text,1):
    if counts[ch]>0:
        missing-=1
    counts[ch]-=1
    while missing==0:
        if best is None or right-left<best[1]-best[0]:
            best=(left,right)
        old=text[left]
        left+=1
        counts[old]+=1
        if counts[old]>0:
            missing+=1
return text[slice(*best)] if best else ''""",
    """assert cover('ADOBECODEBANC','ABC')=='BANC'
assert cover('aabca','aa')=='aa'
assert cover('xxcabca','abc')=='cab'
assert cover('abc','')=='' and cover('a','aa')==''""",
)

feature(
    "knapsack",
    "Return (best value, chosen index list) of a 0/1 knapsack. Items are (nonnegative weight, integer value). Capacity is a nonnegative integer. Maximize total value, tie by fewest items then lexicographically smallest ascending indices. Use dynamic programming.",
    """def total(items,indices):
    return sum(items[i][1] for i in indices)""",
    "choose(items, capacity)",
    """dp=[(0,[]) for _ in range(capacity+1)]
for i,(weight,value) in enumerate(items):
    for c in range(capacity,weight-1,-1):
        old,ids=dp[c-weight]
        candidate=old+value,ids+[i]
        dp[c]=min(dp[c],candidate,key=lambda x:(-x[0],len(x[1]),x[1]))
return dp[-1]""",
    """assert choose([(1,3),(2,4),(3,7)],3)==(7,[2])
assert choose([(0,2),(0,-1),(1,3),(1,3)],1)==(5,[0,2])
assert choose([],3)==(0,[])
assert choose([(1,1)]*35,12)==(12,list(range(12)))""",
)

feature(
    "ordered_tree",
    "Return a flat list of node names in postorder, visiting each node once even when shared. Preserve the order of each child list. Reject reachable directed cycles with ValueError. Missing nodes are leaves. Ignore unreachable cycles.",
    """class Plan:
    def __init__(self, children):
        self.children=children
    def leaves(self):
        return [k for k,v in self.children.items() if not v]""",
    "postorder(self, root)",
    """done, visiting, out = set(),set(),[]
def walk(node):
    if node in visiting:
        raise ValueError(node)
    if node in done:
        return
    visiting.add(node)
    for child in self.children.get(node,[]):
        walk(child)
    visiting.remove(node)
    done.add(node)
    out.append(node)
walk(root)
return out""",
    """p=Plan({'a':['c','b'],'c':['x'],'b':['x','d'],'z':['z']})
assert p.postorder('a')==['x','c','d','b','a']
assert p.postorder('q')==['q']
raises(ValueError,p.postorder,'z')""",
)

category = "debug"
add(
    "chunk_lines",
    "Reassemble incoming text fragments. A line ends at LF. Remove one CR immediately preceding LF even across chunks. Keep empty lines. Emit a final unterminated nonempty suffix unchanged. Do not duplicate a trailing empty line.",
    """def numbered(chunks):
    return list(enumerate(lines(chunks),1))""",
    "lines(chunks)",
    "return [line for chunk in chunks for line in chunk.splitlines()]",
    """out=[]
pending=''
for chunk in chunks:
    parts=(pending+chunk).split(chr(10))
    pending=parts.pop()
    for value in parts:
        out.append(value.removesuffix(chr(13)))
if pending:
    out.append(pending)
return out""",
    """assert lines(['ab','cd'])==['abcd']
assert lines(['a'+chr(13),chr(10)*2,'b'+chr(13)])==['a','','b'+chr(13)]
assert lines(['',chr(10)])==[''] and lines([])==[]
assert numbered(['ab',chr(10)])==[(1,'ab')]""",
)

add(
    "csv_cells",
    "Parse one CSV record using comma delimiter and double quotes. Honor doubled quotes, commas inside quotes and quoted newlines. Preserve leading/trailing spaces in unquoted values. Empty input means one empty field. Reject malformed quoted records and multiple records with ValueError.",
    """def width(row):
    return len(cells(row))""",
    "cells(row)",
    """return [s.strip().strip('"') for s in row.split(',')]""",
    """import csv, io
if row=='':
    return ['']
try:
    rows=list(csv.reader(io.StringIO(row,newline=''),strict=True))
except csv.Error as error:
    raise ValueError(row) from error
if len(rows)!=1:
    raise ValueError(row)
return rows[0]""",
    """assert cells('"a,b",c')==['a,b','c']
assert cells('"a""b", x ,')==['a"b',' x ','']
assert cells('')==[''] and width('x,,')==3
assert cells('"x'+chr(10)+'y"')==['x'+chr(10)+'y']
raises(ValueError,cells,'"oops')
raises(ValueError,cells,'a'+chr(10)+'b')""",
)

add(
    "runs",
    "Coalesce consecutive repeated items into (value,count) tuples, including falsey and unhashable inputs. Preserve order and consume an iterable only once.",
    """def expand(runs):
    return [v for v,n in runs for _ in range(n)]""",
    "encode(items)",
    """result=[]
last=None
n=0
for v in items:
    if last and last!=v:
        result.append((last,n))
        n=0
    last=v
    n+=1
return result""",
    """result=[]
count=0
previous=None
for value in items:
    if count and value!=previous:
        result.append((previous,count))
        count=0
    previous=value
    count+=1
if count:
    result.append((previous,count))
return result""",
    """assert encode([0,0,1])==[(0,2),(1,1)]
assert encode(iter([None,None,[],[]]))==[(None,2),([],2)]
assert encode([])==[] and expand(encode('abbaa'))==list('abbaa')""",
)

add(
    "versions",
    "Compare two dotted nonnegative ASCII integer versions. Ignore trailing zero segments, allow leading zeros, and reject signs, blanks and empty segments with ValueError. Return -1, 0, or 1.",
    """def newer(candidate, installed):
    return compare(candidate,installed)>0""",
    "compare(a, b)",
    "return (a>b)-(a<b)",
    """def parse(value):
    parts=value.split('.')
    if any(not (p.isascii() and p.isdigit()) for p in parts):
        raise ValueError(value)
    numbers=[int(p) for p in parts]
    while numbers and numbers[-1]==0:
        numbers.pop()
    return numbers
left,right=parse(a),parse(b)
return (left>right)-(left<right)""",
    """assert compare('1.10','1.9')==1
assert compare('1.0','01')==0 and compare('0.1','1')==-1
for bad in ['1..2','-1','1.','', ' 1','٢']:
    raises(ValueError,compare,bad,'2')""",
)

add(
    "round_robin",
    "Interleave one item at a time from each input in order. Drop exhausted inputs without stopping the others. Return a lazy generator that supports infinite inputs and treats None as data. Ignore duplicate references to the same iterator object, but read repeated lists independently.",
    """from collections import deque
def sample(streams,n):
    from itertools import islice
    return list(islice(interleave(streams),n))""",
    "interleave(streams)",
    """for group in zip(*streams):
    yield from group""",
    """active=deque()
seen=set()
for source in streams:
    iterator=iter(source)
    if id(iterator) not in seen:
        seen.add(id(iterator))
        active.append(iterator)
while active:
    stream=active.popleft()
    try:
        value=next(stream)
    except StopIteration:
        continue
    yield value
    active.append(stream)""",
    """assert list(interleave([[1,2],[],[3]]))==[1,3,2]
assert list(interleave([[None],['a','b']]))==[None,'a','b']
import itertools
assert sample([itertools.count(),[10]],4)==[0,10,1,2]
assert list(interleave([]))==[]
it=iter([1,2]); xs=[3]
assert list(interleave([it,it,xs,xs]))==[1,3,3,2]""",
)

add(
    "template",
    "Substitute non-nested {key} from a mapping. Preserve unknown or unclosed placeholders. Double opening or closing braces mean one literal brace. Do not expand braces inside replacement values. Convert values using str.",
    """def render_many(lines, values):
    return [render(line,values) for line in lines]""",
    "render(text, values)",
    """for k,v in values.items():
    text=text.replace('{'+k+'}',str(v))
return text""",
    """out=[]
i=0
while i<len(text):
    if text[i:i+2] in ('{{','}}'):
        out.append(text[i])
        i+=2
    elif text[i]=='{' and (end:=text.find('}',i+1))>=0:
        key=text[i+1:end]
        out.append(str(values.get(key,text[i:end+1])))
        i=end+1
    else:
        out.append(text[i])
        i+=1
return ''.join(out)""",
    """assert render('{{x}}',{'x':4})=='{x}'
assert render('{x}/{y}',{'x':'{y}','y':3})=='{y}/3'
assert render('a{b}c{d',{})=='a{b}c{d'
assert render('{{{x}}}',{'x':None})=='{None}'""",
)

add(
    "iso_duration",
    "Parse a nonempty duration like 2h5m3s into integer seconds. Units h,m,s are optional but must appear in that order, at most once. Each unit requires one or more ASCII digits. Reject any extra text with ValueError.",
    """def deadline(start, spec):
    return start+seconds(spec)""",
    "seconds(spec)",
    """import re
return sum(int(s) for s in re.findall('[0-9]+',spec))""",
    """import re
m=re.fullmatch(r'(?:([0-9]+)h)?(?:([0-9]+)m)?(?:([0-9]+)s)?',spec)
if not spec or not m:
    raise ValueError(spec)
hours,minutes,secs=(int(group or 0) for group in m.groups())
return hours*3600+minutes*60+secs""",
    """assert seconds('2h5m3s')==7503
assert seconds('0h01s')==1 and seconds('90m')==5400
for bad in ['1s2m','1h1h','', '3','s',' 1s','2h-1s']:
    raises(ValueError,seconds,bad)""",
)

add(
    "invert_index",
    "Build inverted index term -> sorted list of distinct document IDs. Tokenize on non-alphanumeric runs, casefold first, and exclude stop words case-insensitively. Use the latest text only for repeated document IDs.",
    """def postings(index, term):
    return index.get(term.casefold(),[])""",
    "index_docs(docs, stop)",
    """out={}
for key,text in docs:
    for word in text.lower().split():
        out.setdefault(word,[]).append(key)
return out""",
    """blocked={w.casefold() for w in stop}
index={}
for key,text in sorted(dict(docs).items()):
    clean=''.join(c if c.isalnum() else ' ' for c in text.casefold())
    for word in set(clean.split())-blocked:
        index.setdefault(word,[]).append(key)
return index""",
    """assert index_docs([(2,'Hi hi')],[])=={'hi':[2]}
assert index_docs([(2,'a,b'),(1,'B_a')],['A'])=={'b':[1,2]}
assert index_docs([(3,'old'),(3,'Straße')],[])=={'strasse':[3]}
assert index_docs([],[])=={}""",
)

add(
    "path_glob",
    "Match dotted event topics. A single * matches exactly one segment, ** matches zero or more whole segments. Other segments match literally. Empty strings have no segments. Match entire path.",
    """def split(path):
    return path.split('.') if path else []""",
    "accepts(pattern, path)",
    """a,b=split(pattern),split(path)
return len(a)==len(b) and all(x=='*' or x==y for x,y in zip(a,b))""",
    """from functools import lru_cache
tokens,parts=split(pattern),split(path)
@lru_cache(None)
def visit(i,j):
    if i==len(tokens):
        return j==len(parts)
    if tokens[i]=='**':
        return visit(i+1,j) or (j<len(parts) and visit(i,j+1))
    return j<len(parts) and tokens[i] in ('*',parts[j]) and visit(i+1,j+1)
return visit(0,0)""",
    """assert accepts('a.**.z','a.z')
assert accepts('**.a.*','p.q.a.b') and accepts('**','')
assert not accepts('a.*','a') and not accepts('a','a.b')
assert accepts('**.**.end','end')""",
)

add(
    "compress_ranges",
    "Convert unsorted integers into minimal sorted disjoint inclusive runs of consecutive values, dropping duplicates. Render each singleton as its number, other runs as start..end, joined with commas. Support negative values.",
    """def endpoints(span):
    return span.split('..')""",
    "compact(values)",
    "return ','.join(str(x) for x in sorted(values))",
    """out=[]
start=last=None
for x in sorted(set(values)):
    if last is None:
        start=x
    elif x!=last+1:
        out.append(str(start) if start==last else f'{start}..{last}')
        start=x
    last=x
if last is not None:
    out.append(str(start) if start==last else f'{start}..{last}')
return ','.join(out)""",
    """assert compact([3,1,2,3])=='1..3'
assert compact(iter([0,-2,-1,4,7,8]))=='-2..0,4,7..8'
assert compact([])=='' and compact([4,4])=='4'""",
)

add(
    "priority_merge",
    "Deduplicate (key,priority,payload) rows across sources. Highest integer priority wins, ties favor earlier source then earliest row. Return winning original tuples sorted by descending priority and then by key. Do not compare payloads.",
    """def lookup(rows):
    return {k:value for k,_,value in rows}""",
    "merge(sources)",
    """out={}
for src in sources:
    for row in src:
        out[row[0]]=row
return list(out.values())""",
    """best={}
for source in sources:
    for row in source:
        key,priority,_=row
        current=best.get(key)
        if current is None or priority>current[1]:
            best[key]=row
return sorted(best.values(),key=lambda row:(-row[1],row[0]))""",
    """assert merge([[('x',3,'a')],[('x',1,'b')]])==[('x',3,'a')]
a=('b',4,{}); b=('a',4,None)
assert merge([[a,b,('b',4,[])],[('b',4,7)]])==[b,a]
assert merge([[],[('x',-1,False)]])==[('x',-1,False)]
assert merge([])==[]""",
)

add(
    "weekday",
    "Advance a date by signed business-day count, excluding the starting date. Skip Saturdays, Sundays and supplied holidays in both directions. Return start unchanged for zero. Accept holiday iterators.",
    """from datetime import date, timedelta
def day(s):
    return date.fromisoformat(s)""",
    "advance(start, count, holidays)",
    "return start+timedelta(days=count)",
    """excluded=set(holidays)
step=timedelta(days=1 if count>0 else -1)
remaining=abs(count)
result=start
while remaining:
    result+=step
    if result.weekday()<5 and result not in excluded:
        remaining-=1
return result""",
    """assert advance(day('2024-03-01'),1,[])==day('2024-03-04')
assert advance(day('2024-03-04'),-1,iter([day('2024-03-01')]))==day('2024-02-29')
assert advance(day('2024-03-02'),0,[])==day('2024-03-02')
assert advance(day('2024-03-01'),2,[day('2024-03-04')])==day('2024-03-06')""",
)

add(
    "nearest",
    "Select a sample (timestamp,value) nearest an integer target from an ascending time-sorted list. Prefer earlier timestamps on ties and first occurrence at identical times. Return None if empty or outside inclusive nonnegative tolerance. Reject negative tolerances. Use binary search.",
    """import bisect
def timestamp(row):
    return row[0]""",
    "nearest(rows, target, tolerance)",
    """i=bisect.bisect_left(rows,target,key=timestamp)
return rows[i] if i<len(rows) else None""",
    """if tolerance<0:
    raise ValueError
i=bisect.bisect_left(rows,target,key=timestamp)
if not rows:
    return None
options=rows[max(0,i-1):i+1]
when=min((r[0] for r in options),key=lambda t:(abs(t-target),t))
if abs(when-target)>tolerance:
    return None
return rows[bisect.bisect_left(rows,when,key=timestamp)]""",
    """assert nearest([(1,'a'),(5,'b')],3,2)==(1,'a')
assert nearest([(1,'a'),(1,'b')],2,1)==(1,'a')
assert nearest([],3,4) is None and nearest([(1,0)],8,2) is None
raises(ValueError,nearest,[],1,-1)""",
)

add(
    "aggregate",
    "Parse newline-separated key=value records. Ignore blank lines and lines whose first nonspace character is #. Trim keys and values, split only at the first =, append all values per key in order. Reject missing separators or empty keys with ValueError containing the 1-based line number.",
    """def latest(values):
    return {k:v[-1] for k,v in values.items()}""",
    "read(text)",
    """return {line.split('=')[0]:line.split('=')[-1] for line in text.splitlines()}""",
    """out={}
for number,line in enumerate(text.splitlines(),1):
    line=line.strip()
    if not line or line.startswith('#'):
        continue
    name,sep,value=line.partition('=')
    name=name.strip()
    if not sep or not name:
        raise ValueError(f'line {number}')
    out.setdefault(name,[]).append(value.strip())
return out""",
    """assert read('a=b=c')=={'a':['b=c']}
assert read(chr(10).join(['  # skip',' a =1 ','a=','']))=={'a':['1','']}
assert read('')=={}
for line in ['=bad','oops']:
    try:
        read('a=1'+chr(10)+line)
    except ValueError as error:
        assert '2' in str(error)
    else:
        assert False""",
)

add(
    "moving_mean",
    "Return trailing arithmetic mean after each row of a one-pass stream. Window includes last width positions, including None positions. Ignore None for sums and denominators. Return None for all-missing windows. Reject nonpositive widths. Use O(width) storage.",
    """from collections import deque
def latest(values,width):
    return moving(values,width)[-1]""",
    "moving(values, width)",
    """values=list(values)
return [sum(values[max(0,i-width):i+1])/width for i in range(len(values))]""",
    """if width<=0:
    raise ValueError
window=deque()
out=[]
total=count=0
for value in values:
    window.append(value)
    if value is not None:
        total+=value
        count+=1
    if len(window)>width:
        old=window.popleft()
        if old is not None:
            total-=old
            count-=1
    out.append(total/count if count else None)
return out""",
    """assert moving([2,4,8],2)==[2,3,6]
assert moving(iter([None,0,None,None,4]),2)==[None,0,0,None,4]
assert moving([],1)==[]
raises(ValueError,moving,[],0)""",
)
