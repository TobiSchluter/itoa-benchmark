// zmij_chain866x3 with the low block's last triple stored as 4 bytes, which
// needs a 22-byte buffer (the harness gives 32): what the extra store costs.
#define ZMIJ_NS zmij_chain866x3w
#define ZMIJ_SUFFIX zmij_chain866x3w
#define ZMIJ_U32_JEAIII 1
#define ZMIJ_U64_CHAIN 4
#define ZMIJ_U64_CHAIN_TAIL4 1
#include "zmij_register.inc"
