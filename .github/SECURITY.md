# Security policy

**Supported version:** the latest release on [PyPI](https://pypi.org/project/scalerqec/).

**Report a vulnerability** in private, not in an issue: with a
[security advisory](https://github.com/yezhuoyang/ScaLERQEC/security/advisories/new), or by mail to yezhuoyang@cs.ucla.edu. Say which version you use, what an attacker can
do, and how to repeat it. You get an answer within a week. When a fix is released, the advisory names you, unless you do not want this.

**What to know when you use the package**

* A decoder, a noise model or a code family that you load from someone else is Python code. Run only what you trust.
* `pickle` files, such as saved experiments, can run code when they are loaded. JSON files and `.stim` files cannot.
* The MCP server (`scalerqec serve`) works for one local user over standard input and output. It opens no network port. It reads circuit files and writes reports in
  the folder that you give. Expressions such as `surface_code(5)` are read by a small parser that knows only the codes of the package and never calls `eval`.
* The C++ code uses pybind11 and the standard library only. CI runs its tests with the address, undefined-behaviour and thread sanitizers.
