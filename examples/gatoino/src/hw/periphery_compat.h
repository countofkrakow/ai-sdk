#ifndef GATOINO_HW_PERIPHERY_COMPAT_H_
#define GATOINO_HW_PERIPHERY_COMPAT_H_

// libperiphery installs its headers under different layouts depending on the
// distro package or source build; find gpio.h and i2c.h wherever they are.
#if defined(__has_include)
#  if __has_include(<periphery/gpio.h>) && __has_include(<periphery/i2c.h>)
#    include <periphery/gpio.h>
#    include <periphery/i2c.h>
#  elif __has_include(<gpio.h>) && __has_include(<i2c.h>)
#    include <gpio.h>
#    include <i2c.h>
#  elif __has_include(<periphery.h>)
#    include <periphery.h>
#  elif __has_include(<c-periphery/periphery.h>)
#    include <c-periphery/periphery.h>
#  else
#    error "libperiphery headers not found: expected periphery/{gpio,i2c}.h, gpio.h/i2c.h, or periphery.h"
#  endif
#else
#  include <periphery.h>
#endif

#endif
