// zmij with the 32-bit body on the scalar jeaiii fraction chain (see
// ZMIJ_U32_JEAIII in zmij-int.cc). Compiled at -march=x86-64-v2 so u32/i32
// read directly against zmij_x64_v2, whose body is the SSE4.1 10-digit
// kernel; every other width is identical code.
#define ZMIJ_NS zmij_jeaiii
#define ZMIJ_SUFFIX zmij_jeaiii
#define ZMIJ_U32_JEAIII 1
#include "zmij_register.inc"
