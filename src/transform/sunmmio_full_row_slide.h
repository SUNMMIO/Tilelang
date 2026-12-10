#pragma once
#include <tvm/tir/function.h>
namespace tvm {
namespace tl {
tir::PrimFunc FuseFullRowSlides(tir::PrimFunc func, int full_lanes);
}
} // namespace tvm
