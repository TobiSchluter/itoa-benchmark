// zmij with the 64-bit body as three blocks of 8 + 6 + 6 digits, two folded
// splits and no multiply-back (ZMIJ_U64_CHAIN == 3 in zmij-int.cc); the
// 32-bit body as in zmij_jeaiii. Compiled at -march=x86-64-v2 to read
// against zmij_x64_v2 and the other chain variants.
#define ZMIJ_NS zmij_chain866
#define ZMIJ_SUFFIX zmij_chain866
#define ZMIJ_U32_JEAIII 1
#define ZMIJ_U64_CHAIN 3
#include "zmij_register.inc"
