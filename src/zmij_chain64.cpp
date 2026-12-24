// zmij with both integer bodies on the scalar fraction chain: the 32-bit
// body as in zmij_jeaiii, plus the 64-bit body as two ten-digit chains (see
// ZMIJ_U64_CHAIN in zmij-int.cc). Compiled at -march=x86-64-v2 so u64/i64
// read directly against zmij_x64_v2's SSE4.1 16 + 4 peel; zmij_jeaiii's
// u64 path is byte-identical to v2's and serves as the same-code control.
#define ZMIJ_NS zmij_chain64
#define ZMIJ_SUFFIX zmij_chain64
#define ZMIJ_U32_JEAIII 1
#define ZMIJ_U64_CHAIN 1
#include "zmij_register.inc"
