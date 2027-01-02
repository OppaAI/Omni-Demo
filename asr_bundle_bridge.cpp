#include <exception>
#include <string>
#include "sensevoice_bundle.h"

extern "C" int aiko_extract_sensevoice(const char *bundle) noexcept {
    try { return omnirice_sensevoice_file(bundle); }
    catch (const std::exception &) { return -1; }
}
