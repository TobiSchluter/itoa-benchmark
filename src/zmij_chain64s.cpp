// zmij with the 64-bit body split at 1e10 first and each part then aligned
// and converted by its own chain (ZMIJ_U64_CHAIN == 2 in zmij-int.cc); the
// 32-bit body as in zmij_jeaiii. Compiled at -march=x86-64-v2 to read
// against zmij_x64_v2 and zmij_chain64.
#define ZMIJ_NS zmij_chain64s
#define ZMIJ_SUFFIX zmij_chain64s
#define ZMIJ_U32_JEAIII 1
#define ZMIJ_U64_CHAIN 2
#include "zmij_register.inc"
