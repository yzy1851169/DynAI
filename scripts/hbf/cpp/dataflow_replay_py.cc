#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "dataflow_compile.hpp"
#include "dataflow_replay_core.hpp"

using namespace simai_hbf;

namespace {

struct PyRef {
  PyObject* ptr = nullptr;
  PyRef() = default;
  explicit PyRef(PyObject* p) : ptr(p) {}
  ~PyRef() { Py_XDECREF(ptr); }
  PyRef(const PyRef&) = delete;
  PyRef& operator=(const PyRef&) = delete;
  PyRef(PyRef&& o) noexcept : ptr(o.ptr) { o.ptr = nullptr; }
  PyRef& operator=(PyRef&& o) noexcept {
    if (this != &o) {
      Py_XDECREF(ptr);
      ptr = o.ptr;
      o.ptr = nullptr;
    }
    return *this;
  }
  PyObject* release() {
    PyObject* p = ptr;
    ptr = nullptr;
    return p;
  }
};

struct StrInterner {
  std::unordered_map<std::string, uint32_t> to_id;
  std::vector<std::string> to_str;

  uint32_t intern(const std::string& s) {
    auto it = to_id.find(s);
    if (it != to_id.end()) return it->second;
    uint32_t id = static_cast<uint32_t>(to_str.size());
    to_id.emplace(s, id);
    to_str.push_back(s);
    return id;
  }
};

struct PyKeyInterner {
  PyRef map;
  uint32_t next_id = 0;

  PyKeyInterner() : map(PyDict_New()) {}

  bool intern(PyObject* key, uint32_t& out) {
    PyObject* existing = PyDict_GetItemWithError(map.ptr, key);
    if (existing) {
      out = static_cast<uint32_t>(PyLong_AsUnsignedLong(existing));
      return true;
    }
    if (PyErr_Occurred()) return false;
    uint32_t id = next_id++;
    PyRef val(PyLong_FromUnsignedLong(id));
    if (!val.ptr) return false;
    if (PyDict_SetItem(map.ptr, key, val.ptr) < 0) return false;
    out = id;
    return true;
  }
};

static bool py_to_nonnegative(PyObject* obj, const char* name, double& out) {
  if (PyBool_Check(obj) || (!PyFloat_Check(obj) && !PyLong_Check(obj))) {
    PyErr_Format(PyExc_ValueError, "%s must be a nonnegative number", name);
    return false;
  }
  double v = PyFloat_AsDouble(obj);
  if (v == -1.0 && PyErr_Occurred()) return false;
  if (!std::isfinite(v) || v < 0.0) {
    PyErr_Format(PyExc_ValueError, "%s must be a nonnegative finite number", name);
    return false;
  }
  out = v;
  return true;
}

static bool py_to_string(PyObject* obj, std::string& out) {
  PyRef s(PyObject_Str(obj));
  if (!s.ptr) return false;
  Py_ssize_t len = 0;
  const char* data = PyUnicode_AsUTF8AndSize(s.ptr, &len);
  if (!data) return false;
  out.assign(data, static_cast<size_t>(len));
  return true;
}

static bool py_unicode_to_string(PyObject* obj, std::string& out) {
  if (!PyUnicode_Check(obj)) {
    return py_to_string(obj, out);
  }
  Py_ssize_t len = 0;
  const char* data = PyUnicode_AsUTF8AndSize(obj, &len);
  if (!data) return false;
  out.assign(data, static_cast<size_t>(len));
  return true;
}

struct ReplayContext {
  ReplayInput input;
  StrInterner res_intern;
  StrInterner group_intern;
  StrInterner res_set_intern;
  StrInterner kv_rank_intern;

  bool parse_limits(PyObject* py_capacities, PyObject* py_kv_capacity,
                    PyObject* py_staging_slots) {
    // 1. Parse capacities
    if (py_capacities != Py_None) {
      if (!PyDict_Check(py_capacities)) {
        PyErr_SetString(PyExc_TypeError, "capacities must be a dict or None");
        return false;
      }
      Py_ssize_t pos = 0;
      PyObject *k = nullptr, *v = nullptr;
      while (PyDict_Next(py_capacities, &pos, &k, &v)) {
        input.has_any_capacity = true;
        std::string rname;
        if (!py_unicode_to_string(k, rname)) return false;
        uint32_t rid = res_intern.intern(rname);
        if (rid >= input.capacities.size()) input.capacities.resize(rid + 1);
        auto& cap = input.capacities[rid];
        cap.configured = true;
        if (PyDict_Check(v)) {
          if (PyDict_Size(v) != 3) {
            PyErr_Format(PyExc_ValueError,
                         "directional capacity for %s requires read/write/mixed",
                         rname.c_str());
            return false;
          }
          PyObject* r_obj = PyDict_GetItemString(v, "read");
          PyObject* w_obj = PyDict_GetItemString(v, "write");
          PyObject* m_obj = PyDict_GetItemString(v, "mixed");
          if (!r_obj || !w_obj || !m_obj) {
            PyErr_Format(PyExc_ValueError,
                         "directional capacity for %s requires read/write/mixed",
                         rname.c_str());
            return false;
          }
          double rv, wv, mv;
          if (!py_to_nonnegative(r_obj, "directional capacity", rv) ||
              !py_to_nonnegative(w_obj, "directional capacity", wv) ||
              !py_to_nonnegative(m_obj, "directional capacity", mv)) {
            return false;
          }
          if (rv == 0.0 || wv == 0.0 || mv == 0.0) {
            PyErr_Format(PyExc_ValueError,
                         "directional capacity for %s must be positive", rname.c_str());
            return false;
          }
          cap.directional = true;
          cap.dir[0] = rv;
          cap.dir[1] = wv;
          cap.dir[2] = mv;
        } else {
          double lv;
          if (!py_to_nonnegative(v, "resource capacity", lv)) return false;
          if (lv == 0.0) {
            PyErr_Format(PyExc_ValueError, "resource capacity for %s must be positive",
                         rname.c_str());
            return false;
          }
          cap.directional = false;
          cap.scalar = lv;
        }
      }
    }

    // 2. Parse kv_capacity
    if (py_kv_capacity != Py_None) {
      if (!PyDict_Check(py_kv_capacity)) {
        PyErr_SetString(PyExc_TypeError, "kv_capacity must be a dict or None");
        return false;
      }
      Py_ssize_t pos = 0;
      PyObject *k = nullptr, *v = nullptr;
      while (PyDict_Next(py_kv_capacity, &pos, &k, &v)) {
        std::string rstr;
        if (!py_to_string(k, rstr)) return false;
        double val;
        if (!py_to_nonnegative(v, "KV capacity", val)) return false;
        if (val == 0.0) {
          PyErr_Format(PyExc_ValueError, "KV capacity for %s must be positive",
                       rstr.c_str());
          return false;
        }
        uint32_t kid = kv_rank_intern.intern(rstr);
        if (kid >= input.kv_capacity.size()) input.kv_capacity.resize(kid + 1, -1);
        input.kv_capacity[kid] = static_cast<int64_t>(val);
      }
    }

    // 3. Parse staging_slots
    if (py_staging_slots != Py_None) {
      if (!PyDict_Check(py_staging_slots)) {
        PyErr_SetString(PyExc_TypeError, "staging_slots must be a dict or None");
        return false;
      }
      Py_ssize_t pos = 0;
      PyObject *k = nullptr, *v = nullptr;
      while (PyDict_Next(py_staging_slots, &pos, &k, &v)) {
        std::string rname;
        if (!py_unicode_to_string(k, rname)) return false;
        double val;
        if (!py_to_nonnegative(v, "staging slots", val)) return false;
        if (val == 0.0) {
          PyErr_Format(PyExc_ValueError, "staging slots for %s must be positive",
                       rname.c_str());
          return false;
        }
        if (std::floor(val) != val) {
          PyErr_SetString(PyExc_ValueError, "staging slots must be integers");
          return false;
        }
        uint32_t rid = res_intern.intern(rname);
        if (rid >= input.staging_slots.size()) input.staging_slots.resize(rid + 1, 0);
        input.staging_slots[rid] = static_cast<int64_t>(val);
      }
    }

    return true;
  }
};

struct TemplateParser {
  explicit TemplateParser(ReplayContext& ctx)
      : res_intern(ctx.res_intern), group_intern(ctx.group_intern),
        res_set_intern(ctx.res_set_intern) {}

  StrInterner& res_intern;
  StrInterner& group_intern;
  StrInterner& res_set_intern;
  PyKeyInterner rank_intern;
  PyKeyInterner slot_key_intern;
  PyKeyInterner share_key_intern;
  PyKeyInterner merge_key_intern;

  void finalize(ReplayInput& input) {
    const size_t resources = res_intern.to_str.size();
    input.capacities.resize(resources);
    input.staging_slots.resize(resources, 0);
    input.num_compute_ranks = rank_intern.next_id;
  }

  bool parse(PyObject* evs_obj, RequestTemplate& tmpl) {
    PyRef ev_seq(PySequence_Fast(evs_obj, "events must be a sequence"));
    if (!ev_seq.ptr) return false;
    Py_ssize_t num_evs = PySequence_Fast_GET_SIZE(ev_seq.ptr);
    if (num_evs == 0) {
      PyErr_SetString(PyExc_ValueError, "request has no events");
      return false;
    }

    tmpl.events.resize(num_evs);
    PyRef id_to_local(PyDict_New());
    if (!id_to_local.ptr) return false;

    std::vector<std::vector<std::pair<uint32_t, double>>> outgoing(num_evs);

    // First pass: parse events and register id -> local_idx
    for (Py_ssize_t i = 0; i < num_evs; ++i) {
      PyObject* item = PySequence_Fast_GET_ITEM(ev_seq.ptr, i);
      if (!PyDict_Check(item)) {
        PyErr_SetString(PyExc_TypeError, "each event must be a dict");
        return false;
      }
      PyObject* eid = PyDict_GetItemString(item, "id");
      PyObject* kind_obj = PyDict_GetItemString(item, "kind");
      if (!eid || !kind_obj) {
        PyErr_SetString(PyExc_KeyError, "event requires id and kind");
        return false;
      }
      int dup = PyDict_Contains(id_to_local.ptr, eid);
      if (dup < 0) return false;
      if (dup > 0) {
        PyErr_SetString(PyExc_ValueError, "duplicate event in request");
        return false;
      }
      PyRef idx_obj(PyLong_FromSsize_t(i));
      if (!idx_obj.ptr || PyDict_SetItem(id_to_local.ptr, eid, idx_obj.ptr) < 0) {
        return false;
      }

      std::string kind_str;
      if (!py_unicode_to_string(kind_obj, kind_str)) return false;

      auto& spec = tmpl.events[i];
      if (kind_str == "compute") {
        spec.kind = EventKind::COMPUTE;
        PyObject* rank_obj = PyDict_GetItemString(item, "rank");
        if (!rank_obj) {
          PyErr_SetString(PyExc_KeyError, "compute event requires rank");
          return false;
        }
        uint32_t cr = 0;
        if (!rank_intern.intern(rank_obj, cr)) return false;
        spec.compute_rank = static_cast<int32_t>(cr);
        std::string rstr;
        if (!py_to_string(rank_obj, rstr)) return false;
        spec.res_set_id = res_set_intern.intern("compute:" + rstr);
      } else if (kind_str == "hbm_read" || kind_str == "hbm_write") {
        spec.kind = kind_str == "hbm_read" ? EventKind::HBM_READ : EventKind::HBM_WRITE;
        PyObject* rank = PyDict_GetItemString(item, "rank");
        if (rank && !rank_intern.intern(rank, spec.hbm_rank)) return false;
      } else if (kind_str == "stage_acquire") {
        spec.kind = EventKind::STAGE_ACQUIRE;
      } else if (kind_str == "stage_release") {
        spec.kind = EventKind::STAGE_RELEASE;
      } else if (kind_str == "token") {
        spec.kind = EventKind::TOKEN;
        PyObject* pass_obj = PyDict_GetItemString(item, "pass");
        if (pass_obj && pass_obj != Py_None) {
          spec.pass = PyLong_AsLongLong(pass_obj);
          if (spec.pass == -1 && PyErr_Occurred()) return false;
        }
      } else if (kind_str == "finish") {
        spec.kind = EventKind::FINISH;
        if (tmpl.finish_event_local >= 0) {
          PyErr_SetString(PyExc_ValueError, "multiple finish markers in request");
          return false;
        }
        tmpl.finish_event_local = static_cast<int32_t>(i);
      } else {
        spec.kind = EventKind::OTHER;
      }

      // group_id
      PyObject* group_obj = PyDict_GetItemString(item, "group");
      if (group_obj && group_obj != Py_None) {
        std::string gstr;
        if (!py_unicode_to_string(group_obj, gstr)) return false;
        spec.group_id = group_intern.intern(gstr);
      } else {
        spec.group_id = group_intern.intern(kind_str);
      }

      // direction
      PyObject* dir_obj = PyDict_GetItemString(item, "direction");
      if (dir_obj && dir_obj != Py_None) {
        std::string dstr;
        if (!py_unicode_to_string(dir_obj, dstr)) return false;
        if (dstr == "read") spec.direction = Direction::READ;
        else if (dstr == "write") spec.direction = Direction::WRITE;
        else spec.direction = Direction::MIXED;
      }

      // duration_ns, release_ns, bytes, fixed_latency_ns
      PyObject* dur_obj = PyDict_GetItemString(item, "duration_ns");
      if (dur_obj) {
        if (!py_to_nonnegative(dur_obj, "duration_ns", spec.duration_ns)) return false;
      }
      PyObject* rel_obj = PyDict_GetItemString(item, "release_ns");
      if (rel_obj) {
        if (!py_to_nonnegative(rel_obj, "release_ns", spec.release_ns)) return false;
      }
      PyObject* bytes_obj = PyDict_GetItemString(item, "bytes");
      if (bytes_obj) {
        double b = 0.0;
        if (!py_to_nonnegative(bytes_obj, "bytes", b)) return false;
        if (std::floor(b) != b) {
          PyErr_SetString(PyExc_ValueError, "fractional byte count");
          return false;
        }
        spec.bytes = static_cast<int64_t>(b);
      }
      PyObject* lat_obj = PyDict_GetItemString(item, "fixed_latency_ns");
      if (lat_obj) {
        if (!py_to_nonnegative(lat_obj, "fixed_latency_ns", spec.fixed_latency_ns)) {
          return false;
        }
      }
      if (spec.fixed_latency_ns > spec.duration_ns) {
        PyErr_SetString(PyExc_ValueError, "fixed latency exceeds duration");
        return false;
      }

      // resources / resource
      PyObject* res_obj = PyDict_GetItemString(item, "resources");
      if (!res_obj) res_obj = PyDict_GetItemString(item, "resource");
      spec.res_offset = static_cast<uint32_t>(tmpl.event_resources.size());
      std::string res_joined;
      if (res_obj && res_obj != Py_None) {
        if (PyUnicode_Check(res_obj)) {
          std::string rname;
          if (!py_unicode_to_string(res_obj, rname)) return false;
          uint32_t rid = res_intern.intern(rname);
          tmpl.event_resources.push_back(rid);
          spec.res_count = 1;
          res_joined = rname;
        } else {
          PyRef rseq(PySequence_Fast(res_obj, "resources must be a sequence"));
          if (!rseq.ptr) return false;
          Py_ssize_t rn = PySequence_Fast_GET_SIZE(rseq.ptr);
          for (Py_ssize_t j = 0; j < rn; ++j) {
            std::string rname;
            if (!py_unicode_to_string(PySequence_Fast_GET_ITEM(rseq.ptr, j), rname)) {
              return false;
            }
            uint32_t rid = res_intern.intern(rname);
            // duplicate check
            for (uint32_t prev = spec.res_offset; prev < tmpl.event_resources.size(); ++prev) {
              if (tmpl.event_resources[prev] == rid) {
                PyErr_SetString(PyExc_ValueError, "duplicate resources for event");
                return false;
              }
            }
            tmpl.event_resources.push_back(rid);
            if (j > 0) res_joined += " + ";
            res_joined += rname;
          }
          spec.res_count = static_cast<uint32_t>(rn);
        }
      }
      if (spec.kind != EventKind::COMPUTE && spec.res_count > 0) {
        spec.res_set_id = res_set_intern.intern(res_joined);
      }

      // staging keys
      PyObject* slot_obj = PyDict_GetItemString(item, "slot_key");
      if (slot_obj && slot_obj != Py_None) {
        if (!slot_key_intern.intern(slot_obj, spec.slot_key)) return false;
      }
      PyObject* share_obj = PyDict_GetItemString(item, "share_key");
      if (share_obj && share_obj != Py_None) {
        spec.has_share_key = true;
        if (!share_key_intern.intern(share_obj, spec.share_key)) return false;
      }
      PyObject* stage_res_obj = PyDict_GetItemString(item, "stage_resource");
      if (stage_res_obj && stage_res_obj != Py_None) {
        std::string sr;
        if (!py_unicode_to_string(stage_res_obj, sr)) return false;
        spec.has_stage_resource = true;
        spec.stage_resource = res_intern.intern(sr);
      }

      // merge_key
      PyObject* mk_obj = PyDict_GetItemString(item, "merge_key");
      if (mk_obj && mk_obj != Py_None) {
        if (spec.bytes == 0 || spec.res_count == 0) {
          PyErr_SetString(PyExc_ValueError,
                          "mergeable transfer requires bytes and resources");
          return false;
        }
        spec.has_merge_key = true;
        PyRef res_tuple(PyTuple_New(spec.res_count));
        if (!res_tuple.ptr) return false;
        for (uint32_t j = 0; j < spec.res_count; ++j) {
          PyTuple_SET_ITEM(res_tuple.ptr, j,
                           PyLong_FromUnsignedLong(tmpl.event_resources[spec.res_offset + j]));
        }
        PyRef amount(PyLong_FromLongLong(spec.bytes));
        if (!amount.ptr) return false;
        PyRef full_mk(PyTuple_Pack(4, kind_obj, res_tuple.ptr, mk_obj, amount.ptr));
        if (!full_mk.ptr) return false;
        if (!merge_key_intern.intern(full_mk.ptr, spec.base_merge_key)) return false;
      }
    }

    // Second pass: resolve dependencies
    for (Py_ssize_t i = 0; i < num_evs; ++i) {
      PyObject* item = PySequence_Fast_GET_ITEM(ev_seq.ptr, i);
      PyObject* deps_obj = PyDict_GetItemString(item, "deps");
      if (!deps_obj || deps_obj == Py_None) continue;
      if (PyDict_Check(deps_obj)) {
        Py_ssize_t pos = 0;
        PyObject *dk = nullptr, *dv = nullptr;
        uint32_t cnt = 0;
        while (PyDict_Next(deps_obj, &pos, &dk, &dv)) {
          PyObject* dep_local_obj = PyDict_GetItemWithError(id_to_local.ptr, dk);
          if (!dep_local_obj) {
            if (!PyErr_Occurred()) {
              PyErr_SetString(PyExc_ValueError, "unknown dependency of event");
            }
            return false;
          }
          double lag = 0.0;
          if (!py_to_nonnegative(dv, "dependency lag", lag)) return false;
          uint32_t dep_local = static_cast<uint32_t>(PyLong_AsUnsignedLong(dep_local_obj));
          outgoing[dep_local].emplace_back(static_cast<uint32_t>(i), lag);
          ++cnt;
        }
        tmpl.events[i].initial_remaining_deps = cnt;
      } else {
        PyRef dseq(PySequence_Fast(deps_obj, "deps must be a dict or sequence"));
        if (!dseq.ptr) return false;
        Py_ssize_t dn = PySequence_Fast_GET_SIZE(dseq.ptr);
        std::unordered_set<uint32_t> seen_deps;
        seen_deps.reserve(dn);
        for (Py_ssize_t j = 0; j < dn; ++j) {
          PyObject* dk = PySequence_Fast_GET_ITEM(dseq.ptr, j);
          PyObject* dep_local_obj = PyDict_GetItemWithError(id_to_local.ptr, dk);
          if (!dep_local_obj) {
            if (!PyErr_Occurred()) {
              PyErr_SetString(PyExc_ValueError, "unknown dependency of event");
            }
            return false;
          }
          uint32_t dep_local = static_cast<uint32_t>(PyLong_AsUnsignedLong(dep_local_obj));
          if (!seen_deps.insert(dep_local).second) {
            PyErr_SetString(PyExc_ValueError, "duplicate dependency of event");
            return false;
          }
          outgoing[dep_local].emplace_back(static_cast<uint32_t>(i), 0.0);
        }
        tmpl.events[i].initial_remaining_deps = static_cast<uint32_t>(dn);
      }
    }

    // Flatten outgoing edges into CSR
    for (Py_ssize_t i = 0; i < num_evs; ++i) {
      tmpl.events[i].dep_offset = static_cast<uint32_t>(tmpl.dep_targets.size());
      tmpl.events[i].dep_count = static_cast<uint32_t>(outgoing[i].size());
      for (const auto& edge : outgoing[i]) {
        tmpl.dep_targets.push_back(edge.first);
        tmpl.dep_lags.push_back(edge.second);
      }
    }
    return true;
  }
};

struct RequestBatch {
  explicit RequestBatch(PyObject* requests)
      : seq(PySequence_Fast(requests, "requests must be a sequence")),
        seen_ids(PySet_New(nullptr)) {}

  PyRef seq;
  PyRef seen_ids;
  std::vector<RequestInput> requests;
  std::vector<PyRef> ids;
  std::vector<PyRef> arrivals;
  std::vector<uint8_t> kv_rank_seen;

  bool parse(StrInterner& kv_ranks) {
    if (!seq.ptr || !seen_ids.ptr) return false;
    auto count = PySequence_Fast_GET_SIZE(seq.ptr);
    if (count == 0) {
      PyErr_SetString(PyExc_ValueError, "expected at least one request");
      return false;
    }
    requests.resize(count);
    ids.resize(count);
    arrivals.resize(count);
    for (Py_ssize_t r = 0; r < count; ++r) {
      PyObject* row = PySequence_Fast_GET_ITEM(seq.ptr, r);
      if (!PyDict_Check(row)) {
        PyErr_SetString(PyExc_TypeError, "each request must be a dict");
        return false;
      }
      PyObject* id = PyDict_GetItemString(row, "id");
      PyObject* arrival = PyDict_GetItemString(row, "arrival_ns");
      if (!id || !arrival) {
        PyErr_SetString(PyExc_KeyError, "request requires id and arrival_ns");
        return false;
      }
      int contains = PySet_Contains(seen_ids.ptr, id);
      if (contains < 0) return false;
      if (contains > 0) {
        PyErr_SetString(PyExc_ValueError, "duplicate request id");
        return false;
      }
      if (PySet_Add(seen_ids.ptr, id) < 0) return false;
      Py_INCREF(id);
      ids[r] = PyRef(id);
      Py_INCREF(arrival);
      arrivals[r] = PyRef(arrival);
      auto& request = requests[r];
      if (!py_to_nonnegative(arrival, "arrival_ns", request.arrival_ns)) return false;

      if (PyObject* kv_bytes = PyDict_GetItemString(row, "kv_bytes");
          kv_bytes && kv_bytes != Py_None) {
        if (!PyDict_Check(kv_bytes)) {
          PyErr_SetString(PyExc_TypeError, "kv_bytes must be a dict");
          return false;
        }
        Py_ssize_t pos = 0;
        PyObject *rank = nullptr, *bytes = nullptr;
        while (PyDict_Next(kv_bytes, &pos, &rank, &bytes)) {
          std::string key;
          double size;
          if (!py_to_string(rank, key) || !py_to_nonnegative(bytes, "kv_bytes", size)) {
            return false;
          }
          auto kid = kv_ranks.intern(key);
          if (kid >= kv_rank_seen.size()) kv_rank_seen.resize(kid + 1);
          kv_rank_seen[kid] = 1;
          request.kv_bytes.emplace_back(kid, static_cast<int64_t>(size));
        }
      }
    }
    return true;
  }
};

static PyObject* replay_time(double value, bool integral) {
  if (integral && value >= 0 && value < 0x1p63) {
    return PyLong_FromLongLong(static_cast<int64_t>(value));
  }
  return PyFloat_FromDouble(value);
}

static PyObject* simulate(const ReplayContext& context, const RequestBatch& batch,
                          const StrInterner& kv_rank_intern,
                          const std::vector<PyObject*>& template_events_objs = {}) {
  const auto& input = context.input;
  const auto& res_intern = context.res_intern;
  const auto& group_intern = context.group_intern;
  const auto& res_set_intern = context.res_set_intern;
  const auto& req_id_objs = batch.ids;
  const auto& kv_rank_seen = batch.kv_rank_seen;
  const auto num_reqs = static_cast<Py_ssize_t>(batch.requests.size());
  const bool integer_ticks = input.streaming && !input.hbm_configs.empty();
  ReplayOutput out;
  std::string err_msg;
  int err_kind = 0;  // 0=ok, 1=ValueError, 2=RuntimeError
  Py_BEGIN_ALLOW_THREADS
  try {
    out = run_replay(input, batch.requests);
  } catch (const ReplayValueError& e) {
    err_kind = 1;
    err_msg = e.what();
  } catch (const ReplayRuntimeError& e) {
    err_kind = 2;
    err_msg = e.what();
  } catch (const std::exception& e) {
    err_kind = 2;
    err_msg = e.what();
  }
  Py_END_ALLOW_THREADS

  if (err_kind == 1) {
    PyErr_SetString(PyExc_ValueError, err_msg.c_str());
    return nullptr;
  } else if (err_kind == 2) {
    PyErr_SetString(PyExc_RuntimeError, err_msg.c_str());
    return nullptr;
  }

  // 6. Build Python result dict
  PyRef res_dict(PyDict_New());
  if (!res_dict.ptr) return nullptr;

  PyRef req_list(PyList_New(num_reqs));
  if (!req_list.ptr) return nullptr;

  double min_arrival = out.requests.front().arrival_ns;
  bool integer_min_arrival = false;
  for (Py_ssize_t r = 0; r < num_reqs; ++r) {
    const auto& rr = out.requests[r];
    PyRef row(PyDict_New());
    if (!row.ptr) return nullptr;

    PyDict_SetItemString(row.ptr, "id", req_id_objs[r].ptr);
    auto set_time = [&](const char* k, double v, bool integral) {
      PyRef o(replay_time(v, integral));
      PyDict_SetItemString(row.ptr, k, o.ptr);
    };
    PyObject* arrival = batch.arrivals[r].ptr;
    const bool integer_arrival = integer_ticks && PyLong_Check(arrival);
    if (r == 0 || rr.arrival_ns < min_arrival) {
      min_arrival = rr.arrival_ns;
      integer_min_arrival = integer_arrival;
    }
    if (input.streaming) {
      PyDict_SetItemString(row.ptr, "arrival_ns", arrival);
    } else {
      set_time("arrival_ns", rr.arrival_ns, false);
    }
    set_time("start_ns", rr.start_ns, integer_ticks);
    set_time("finish_ns", rr.finish_ns, integer_ticks);
    set_time("queue_ns", rr.start_ns - rr.arrival_ns, integer_arrival);
    set_time("service_ns", rr.finish_ns - rr.start_ns, integer_ticks);
    set_time("latency_ns", rr.finish_ns - rr.arrival_ns, integer_arrival);

    if (!rr.tokens.empty()) {
      set_time("ttft_ns", rr.tokens.front().second - rr.arrival_ns, integer_arrival);
    } else {
      PyDict_SetItemString(row.ptr, "ttft_ns", Py_None);
    }
    if (rr.tokens.size() > 1) {
      double tpot = (rr.tokens.back().second - rr.tokens.front().second) /
                    static_cast<double>(rr.tokens.size() - 1);
      set_time("tpot_ns", tpot, false);
    } else {
      PyDict_SetItemString(row.ptr, "tpot_ns", Py_None);
    }

    PyRef tok_list(PyList_New(static_cast<Py_ssize_t>(rr.tokens.size())));
    for (size_t i = 0; i < rr.tokens.size(); ++i) {
      PyList_SET_ITEM(tok_list.ptr, i, replay_time(rr.tokens[i].second, integer_ticks));
    }
    PyDict_SetItemString(row.ptr, "token_ticks_ns", tok_list.ptr);

    if (!input.streaming) {
      // critical_path_ns (sorted by key)
      std::map<std::string, double> cp_sorted;
      for (const auto& kv : rr.critical_path) {
        cp_sorted[group_intern.to_str[kv.first]] += kv.second;
      }
      cp_sorted["dependency_gap"] += rr.dependency_gap_ns;
      PyRef cp_dict(PyDict_New());
      for (const auto& kv : cp_sorted) {
        PyRef val(PyFloat_FromDouble(kv.second));
        PyDict_SetItemString(cp_dict.ptr, kv.first.c_str(), val.ptr);
      }
      PyDict_SetItemString(row.ptr, "critical_path_ns", cp_dict.ptr);

      // critical_path_by_resource_set_ns (sorted by key)
      std::map<std::string, double> cpr_sorted;
      for (const auto& kv : rr.critical_path_by_resource_set) {
        cpr_sorted[res_set_intern.to_str[kv.first]] += kv.second;
      }
      PyRef cpr_dict(PyDict_New());
      for (const auto& kv : cpr_sorted) {
        PyRef val(PyFloat_FromDouble(kv.second));
        PyDict_SetItemString(cpr_dict.ptr, kv.first.c_str(), val.ptr);
      }
      PyDict_SetItemString(row.ptr, "critical_path_by_resource_set_ns", cpr_dict.ptr);
    }

    // transfer_bytes (sorted by key)
    std::map<std::string, int64_t> tb_sorted;
    for (const auto& kv : rr.transfer_bytes) {
      tb_sorted[group_intern.to_str[kv.first]] += kv.second;
    }
    PyRef tb_dict(PyDict_New());
    for (const auto& kv : tb_sorted) {
      PyRef val(PyLong_FromLongLong(kv.second));
      PyDict_SetItemString(tb_dict.ptr, kv.first.c_str(), val.ptr);
    }
    PyDict_SetItemString(row.ptr, "transfer_bytes", tb_dict.ptr);

    PyRef mt(PyLong_FromLongLong(rr.merged_transfers));
    PyDict_SetItemString(row.ptr, "merged_transfers", mt.ptr);

    PyList_SET_ITEM(req_list.ptr, r, row.release());
  }

  PyDict_SetItemString(res_dict.ptr, "requests", req_list.ptr);
  {
    PyRef v(replay_time(out.makespan_ns, integer_min_arrival));
    PyDict_SetItemString(res_dict.ptr, "makespan_ns", v.ptr);
  }
  {
    PyRef v(replay_time(out.drained_tick_ns, integer_ticks));
    PyDict_SetItemString(res_dict.ptr, "drained_tick_ns", v.ptr);
  }

  // kv_peak_bytes
  PyRef kv_peak_dict(PyDict_New());
  for (size_t k = 0; k < out.kv_peak.size(); ++k) {
    if (k < kv_rank_seen.size() && kv_rank_seen[k]) {
      PyRef v(PyLong_FromLongLong(out.kv_peak[k]));
      PyDict_SetItemString(kv_peak_dict.ptr, kv_rank_intern.to_str[k].c_str(), v.ptr);
    }
  }
  PyDict_SetItemString(res_dict.ptr, "kv_peak_bytes", kv_peak_dict.ptr);

  // staging_peak_slots
  PyRef stg_peak_dict(PyDict_New());
  for (size_t k = 0; k < out.staging_peak.size(); ++k) {
    if (out.staging_peak[k] > 0) {
      PyRef v(PyLong_FromLongLong(out.staging_peak[k]));
      PyDict_SetItemString(stg_peak_dict.ptr, res_intern.to_str[k].c_str(), v.ptr);
    }
  }
  PyDict_SetItemString(res_dict.ptr, "staging_peak_slots", stg_peak_dict.ptr);

  if (input.streaming) {
    PyRef inflight(PyLong_FromUnsignedLong(out.inflight_peak));
    PyRef admission(PyLong_FromUnsignedLong(out.admission_queue_peak));
    PyDict_SetItemString(res_dict.ptr, "inflight_peak", inflight.ptr);
    PyDict_SetItemString(res_dict.ptr, "admission_queue_peak", admission.ptr);
  }

  // Optional events list
  if (input.include_events) {
    PyRef ev_list(PyList_New(static_cast<Py_ssize_t>(out.events.size())));
    if (!ev_list.ptr) return nullptr;
    size_t gid = 0;
    for (Py_ssize_t r = 0; r < num_reqs; ++r) {
      uint32_t tidx = batch.requests[r].template_idx;
      const auto& tmpl = input.templates[tidx];
      PyRef ev_seq(PySequence_Fast(template_events_objs[tidx], "events"));
      for (size_t i = 0; i < tmpl.events.size(); ++i, ++gid) {
        PyObject* item = PySequence_Fast_GET_ITEM(ev_seq.ptr, static_cast<Py_ssize_t>(i));
        const auto& er = out.events[gid];
        const auto& spec = tmpl.events[i];

        PyRef ed(PyDict_New());
        PyDict_SetItemString(ed.ptr, "request_id", req_id_objs[r].ptr);
        PyDict_SetItemString(ed.ptr, "id", PyDict_GetItemString(item, "id"));
        PyDict_SetItemString(ed.ptr, "kind", PyDict_GetItemString(item, "kind"));

        auto copy_opt = [&](const char* k) {
          PyObject* v = PyDict_GetItemString(item, k);
          PyDict_SetItemString(ed.ptr, k, v ? v : Py_None);
        };
        copy_opt("rank");
        copy_opt("phase");
        copy_opt("pass");
        copy_opt("group");
        copy_opt("peer");

        PyRef rtuple(PyTuple_New(spec.res_count));
        for (uint32_t j = 0; j < spec.res_count; ++j) {
          const auto& rn = res_intern.to_str[tmpl.event_resources[spec.res_offset + j]];
          PyTuple_SET_ITEM(rtuple.ptr, j, PyUnicode_FromStringAndSize(rn.data(), rn.size()));
        }
        PyDict_SetItemString(ed.ptr, "resources", rtuple.ptr);

        auto set_edbl = [&](const char* k, double v) {
          PyRef o(PyFloat_FromDouble(v));
          PyDict_SetItemString(ed.ptr, k, o.ptr);
        };
        set_edbl("ready_ns", er.ready_ns);
        set_edbl("start_ns", er.start_ns);
        set_edbl("finish_ns", er.finish_ns);
        set_edbl("queue_ns", er.start_ns - er.ready_ns);
        set_edbl("baseline_ns", spec.duration_ns);

        PyRef b_obj(PyLong_FromLongLong(er.merged ? 0 : spec.bytes));
        PyDict_SetItemString(ed.ptr, "bytes", b_obj.ptr);
        PyDict_SetItemString(ed.ptr, "merged", er.merged ? Py_True : Py_False);

        PyList_SET_ITEM(ev_list.ptr, static_cast<Py_ssize_t>(gid), ed.release());
      }
    }
    PyDict_SetItemString(res_dict.ptr, "events", ev_list.ptr);
  }

  return res_dict.release();
}

static PyObject* py_replay(PyObject* /*self*/, PyObject* args, PyObject* kwargs) {
  static const char* kwlist[] = {"requests",      "capacities",    "max_inflight",
                                 "kv_capacity",   "staging_slots", "include_events",
                                 nullptr};
  PyObject* py_requests = nullptr;
  PyObject* py_capacities = Py_None;
  PyObject* py_max_inflight = nullptr;
  PyObject* py_kv_capacity = Py_None;
  PyObject* py_staging_slots = Py_None;
  int include_events = 1;

  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "O|OOOOp",
                                   const_cast<char**>(kwlist), &py_requests,
                                   &py_capacities, &py_max_inflight,
                                   &py_kv_capacity, &py_staging_slots,
                                   &include_events)) {
    return nullptr;
  }

  ReplayContext context;
  auto& input = context.input;
  input.include_events = include_events != 0;
  if (!context.parse_limits(py_capacities, py_kv_capacity, py_staging_slots)) return nullptr;
  if (py_max_inflight && py_max_inflight != Py_None) {
    double limit;
    if (!py_to_nonnegative(py_max_inflight, "max_inflight", limit)) return nullptr;
    if (std::floor(limit) != limit || limit > UINT32_MAX) {
      PyErr_SetString(PyExc_ValueError, "max_inflight must be a supported integer");
      return nullptr;
    }
    input.max_inflight = static_cast<uint32_t>(limit);
  }

  RequestBatch batch(py_requests);
  if (!batch.parse(context.kv_rank_intern)) return nullptr;
  TemplateParser parser(context);
  std::vector<PyObject*> template_events;
  std::unordered_map<PyObject*, uint32_t> template_cache;
  for (size_t r = 0; r < batch.requests.size(); ++r) {
    PyObject* row = PySequence_Fast_GET_ITEM(batch.seq.ptr, r);
    PyObject* events = PyDict_GetItemString(row, "events");
    if (!events) {
      PyErr_SetString(PyExc_KeyError, "request requires events");
      return nullptr;
    }
    auto [it, added] = template_cache.emplace(events, input.templates.size());
    batch.requests[r].template_idx = it->second;
    if (added) {
      template_events.push_back(events);
      input.templates.emplace_back();
      if (!parser.parse(events, input.templates.back())) return nullptr;
    }
  }
  parser.finalize(input);
  return simulate(context, batch, context.kv_rank_intern, template_events);
}

constexpr char kSegmentContext[] = "simai_hbf.SegmentReplay";

static PyObject* py_prepare_segments(PyObject*, PyObject* args) {
  PyObject *templates, *capacities, *kv_capacity, *staging_slots, *configs;
  if (!PyArg_ParseTuple(args, "OOOOO", &templates, &capacities, &kv_capacity,
                        &staging_slots, &configs)) return nullptr;
  if (!PyDict_Check(configs)) {
    PyErr_SetString(PyExc_TypeError, "HBM configurations must be a dict");
    return nullptr;
  }
  PyRef rows(PySequence_Fast(templates, "templates must be a sequence"));
  if (!rows.ptr) return nullptr;
  auto context = std::make_unique<ReplayContext>();
  auto& input = context->input;
  input.streaming = true;
  if (!context->parse_limits(capacities, kv_capacity, staging_slots)) return nullptr;

  TemplateParser parser(*context);
  const auto count = PySequence_Fast_GET_SIZE(rows.ptr);
  input.templates.resize(count);
  for (Py_ssize_t i = 0; i < count; ++i) {
    if (!parser.parse(PySequence_Fast_GET_ITEM(rows.ptr, i), input.templates[i])) return nullptr;
  }
  Py_ssize_t pos = 0;
  PyObject *rank = nullptr, *values = nullptr;
  while (PyDict_Next(configs, &pos, &rank, &values)) {
    AstraSim::Memory::HbmCalibratedModel::Config cfg;
    int small_request_cap;
    if (!PyArg_ParseTuple(values, "dIIdddddp", &cfg.peak_Bps, &cfg.total_pcs,
                          &cfg.burst_bytes, &cfg.eff_read, &cfg.eff_write, &cfg.eff_rw,
                          &cfg.base_lat_read_ns, &cfg.base_lat_write_ns,
                          &small_request_cap)) return nullptr;
    cfg.small_req_pc_cap = small_request_cap != 0;
    uint32_t rank_id;
    if (!parser.rank_intern.intern(rank, rank_id)) return nullptr;
    input.hbm_configs.emplace_back(rank_id, cfg);
  }
  parser.finalize(input);
  PyObject* capsule = PyCapsule_New(context.get(), kSegmentContext, [](PyObject* capsule) {
    delete static_cast<ReplayContext*>(PyCapsule_GetPointer(capsule, kSegmentContext));
  });
  if (capsule) context.release();
  return capsule;
}

static PyObject* py_replay_segments(PyObject*, PyObject* args) {
  PyObject *capsule, *requests;
  if (!PyArg_ParseTuple(args, "OO", &capsule, &requests)) return nullptr;
  const auto* context = static_cast<const ReplayContext*>(
      PyCapsule_GetPointer(capsule, kSegmentContext));
  if (!context) return nullptr;

  RequestBatch batch(requests);
  auto kv_ranks = context->kv_rank_intern;
  if (!batch.parse(kv_ranks)) return nullptr;
  for (size_t r = 0; r < batch.requests.size(); ++r) {
    PyObject* row = PySequence_Fast_GET_ITEM(batch.seq.ptr, r);
    PyObject* spans = PyDict_GetItemString(row, "segments");
    if (!spans) {
      PyErr_SetString(PyExc_KeyError, "request requires segments");
      return nullptr;
    }
    PyRef seq(PySequence_Fast(spans, "segments must be a sequence"));
    if (!seq.ptr) return nullptr;
    const auto count = PySequence_Fast_GET_SIZE(seq.ptr);
    auto& segments = batch.requests[r].segments;
    segments.reserve(count);
    for (Py_ssize_t i = 0; i < count; ++i) {
      Py_ssize_t index, repeat;
      if (!PyArg_ParseTuple(PySequence_Fast_GET_ITEM(seq.ptr, i), "nn", &index, &repeat)) {
        return nullptr;
      }
      if (index < 0 || static_cast<size_t>(index) >= context->input.templates.size() ||
          repeat <= 0 || static_cast<uint64_t>(repeat) > UINT32_MAX) {
        PyErr_SetString(PyExc_ValueError, "invalid segment template index or repeat count");
        return nullptr;
      }
      segments.push_back({static_cast<uint32_t>(index), static_cast<uint32_t>(repeat)});
    }
  }
  return simulate(*context, batch, kv_ranks);
}

static PyObject* py_compile_phase(PyObject* /*self*/, PyObject* args, PyObject* kwargs) {
  static const char* kwlist[] = {"directory", "meta", "origin", nullptr};
  const char* dir_str = nullptr;
  PyObject* meta_dict = nullptr;
  long long origin = 0;
  if (!PyArg_ParseTupleAndKeywords(args, kwargs, "sO|L",
                                   const_cast<char**>(kwlist), &dir_str,
                                   &meta_dict, &origin)) {
    return nullptr;
  }
  if (!PyDict_Check(meta_dict)) {
    PyErr_SetString(PyExc_TypeError, "meta must be a dict");
    return nullptr;
  }
  CompileMetaInput meta;
  PyObject* ph = PyDict_GetItemString(meta_dict, "phase");
  PyObject* rk = PyDict_GetItemString(meta_dict, "ranks");
  PyObject* ps = PyDict_GetItemString(meta_dict, "passes");
  PyObject* fl = PyDict_GetItemString(meta_dict, "flows");
  PyObject* cm = PyDict_GetItemString(meta_dict, "completion_ns");
  PyObject* gp = PyDict_GetItemString(meta_dict, "gpus_per_node");
  if (!ph || !rk || !ps || !fl || !cm || !gp) {
    PyErr_SetString(PyExc_KeyError, "meta missing required fields");
    return nullptr;
  }
  if (!py_unicode_to_string(ph, meta.phase)) return nullptr;
  meta.ranks = static_cast<int32_t>(PyLong_AsLong(rk));
  meta.passes = static_cast<int32_t>(PyLong_AsLong(ps));
  meta.flows = PyLong_AsLongLong(fl);
  meta.completion_ns = PyLong_AsLongLong(cm);
  meta.gpus_per_node = static_cast<int32_t>(PyLong_AsLong(gp));
  if (PyErr_Occurred()) return nullptr;

  CompiledPhase cp;
  std::string err_msg;
  int err_kind = 0;
  Py_BEGIN_ALLOW_THREADS
  try {
    cp = compile_phase_cpp(dir_str, meta, static_cast<int64_t>(origin));
  } catch (const ReplayValueError& e) {
    err_kind = 1;
    err_msg = e.what();
  } catch (const std::exception& e) {
    err_kind = 2;
    err_msg = e.what();
  }
  Py_END_ALLOW_THREADS

  if (err_kind == 1) {
    PyErr_SetString(PyExc_ValueError, err_msg.c_str());
    return nullptr;
  } else if (err_kind == 2) {
    PyErr_SetString(PyExc_RuntimeError, err_msg.c_str());
    return nullptr;
  }

  // Convert CompiledPhase -> Python objects
  size_t n = cp.events.size();
  std::vector<PyRef> id_objs(n);
  for (size_t i = 0; i < n; ++i) {
    id_objs[i] = PyRef(PyUnicode_FromStringAndSize(cp.events[i].id.data(), cp.events[i].id.size()));
    if (!id_objs[i].ptr) return nullptr;
  }

  PyRef phase_obj(PyUnicode_FromStringAndSize(meta.phase.data(), meta.phase.size()));
  PyRef events_list(PyList_New(static_cast<Py_ssize_t>(n)));
  PyRef bounds_dict(PyDict_New());
  if (!phase_obj.ptr || !events_list.ptr || !bounds_dict.ptr) return nullptr;

  for (size_t i = 0; i < n; ++i) {
    const auto& ev = cp.events[i];
    PyRef row(PyDict_New());
    if (!row.ptr) return nullptr;
    PyDict_SetItemString(row.ptr, "id", id_objs[i].ptr);
    {
      PyRef k(PyUnicode_FromStringAndSize(ev.kind.data(), ev.kind.size()));
      PyDict_SetItemString(row.ptr, "kind", k.ptr);
    }
    {
      PyRef v(PyLong_FromLong(ev.rank));
      PyDict_SetItemString(row.ptr, "rank", v.ptr);
    }
    PyDict_SetItemString(row.ptr, "phase", phase_obj.ptr);
    {
      PyRef v(PyLong_FromLongLong(ev.release_ns));
      PyDict_SetItemString(row.ptr, "release_ns", v.ptr);
    }
    {
      PyRef v(PyLong_FromLongLong(ev.duration_ns));
      PyDict_SetItemString(row.ptr, "duration_ns", v.ptr);
    }
    {
      PyRef v(PyLong_FromLongLong(ev.pass));
      PyDict_SetItemString(row.ptr, "pass", v.ptr);
    }
    PyRef deps_dict(PyDict_New());
    for (const auto& d : ev.deps) {
      PyRef lag(PyLong_FromLongLong(d.second));
      PyDict_SetItem(deps_dict.ptr, id_objs[d.first].ptr, lag.ptr);
    }
    PyDict_SetItemString(row.ptr, "deps", deps_dict.ptr);

    if (ev.has_bytes) {
      PyRef v(PyLong_FromLongLong(ev.bytes));
      PyDict_SetItemString(row.ptr, "bytes", v.ptr);
    }
    if (ev.has_payload_bytes) {
      PyRef v(PyLong_FromLongLong(ev.payload_bytes));
      PyDict_SetItemString(row.ptr, "payload_bytes", v.ptr);
    }
    if (ev.has_fixed_latency) {
      PyRef v(PyFloat_FromDouble(ev.fixed_latency_ns));
      PyDict_SetItemString(row.ptr, "fixed_latency_ns", v.ptr);
    }
    if (!ev.resources.empty()) {
      PyRef rlist(PyList_New(static_cast<Py_ssize_t>(ev.resources.size())));
      for (size_t j = 0; j < ev.resources.size(); ++j) {
        PyList_SET_ITEM(rlist.ptr, static_cast<Py_ssize_t>(j),
                        PyUnicode_FromStringAndSize(ev.resources[j].data(), ev.resources[j].size()));
      }
      PyDict_SetItemString(row.ptr, "resources", rlist.ptr);
    }
    if (ev.has_detail) {
      PyRef v(PyUnicode_FromStringAndSize(ev.detail.data(), ev.detail.size()));
      PyDict_SetItemString(row.ptr, "detail", v.ptr);
    }
    if (ev.has_direction) {
      PyRef v(PyUnicode_FromStringAndSize(ev.direction.data(), ev.direction.size()));
      PyDict_SetItemString(row.ptr, "direction", v.ptr);
    }
    if (ev.has_merge_key) {
      PyRef v(PyUnicode_FromStringAndSize(ev.merge_key.data(), ev.merge_key.size()));
      PyDict_SetItemString(row.ptr, "merge_key", v.ptr);
    }
    if (ev.has_slot_key) {
      PyRef v(PyUnicode_FromStringAndSize(ev.slot_key.data(), ev.slot_key.size()));
      PyDict_SetItemString(row.ptr, "slot_key", v.ptr);
    }
    if (ev.has_share_key) {
      PyRef v(PyUnicode_FromStringAndSize(ev.share_key.data(), ev.share_key.size()));
      PyDict_SetItemString(row.ptr, "share_key", v.ptr);
    }
    if (ev.has_stage_resource) {
      PyRef v(PyUnicode_FromStringAndSize(ev.stage_resource.data(), ev.stage_resource.size()));
      PyDict_SetItemString(row.ptr, "stage_resource", v.ptr);
    }
    if (ev.has_peer) {
      PyRef v(PyLong_FromLong(ev.peer));
      PyDict_SetItemString(row.ptr, "peer", v.ptr);
    }
    if (ev.has_algorithm) {
      PyRef v(PyLong_FromLong(ev.algorithm));
      PyDict_SetItemString(row.ptr, "algorithm", v.ptr);
    }
    if (ev.has_protocol) {
      PyRef v(PyLong_FromLong(ev.protocol));
      PyDict_SetItemString(row.ptr, "protocol", v.ptr);
    }
    if (ev.has_group) {
      PyRef v(PyUnicode_FromStringAndSize(ev.group.data(), ev.group.size()));
      PyDict_SetItemString(row.ptr, "group", v.ptr);
    }
    if (ev.has_launch_gap) {
      PyRef v(PyLong_FromLongLong(ev.launch_gap_ns));
      PyDict_SetItemString(row.ptr, "launch_gap_ns", v.ptr);
    }

    PyList_SET_ITEM(events_list.ptr, static_cast<Py_ssize_t>(i), row.release());

    PyRef btuple(PyTuple_New(2));
    PyTuple_SET_ITEM(btuple.ptr, 0, PyLong_FromLongLong(ev.start_bound));
    PyTuple_SET_ITEM(btuple.ptr, 1, PyLong_FromLongLong(ev.end_bound));
    PyDict_SetItem(bounds_dict.ptr, id_objs[i].ptr, btuple.ptr);
  }

  auto build_nested_cfg = [](const std::map<int32_t, std::map<std::string, std::string>>& m) {
    PyRef d(PyDict_New());
    for (const auto& kv : m) {
      PyRef k(PyLong_FromLong(kv.first));
      PyRef inner(PyDict_New());
      for (const auto& ikv : kv.second) {
        PyRef iv(PyUnicode_FromStringAndSize(ikv.second.data(), ikv.second.size()));
        PyDict_SetItemString(inner.ptr, ikv.first.c_str(), iv.ptr);
      }
      PyDict_SetItem(d.ptr, k.ptr, inner.ptr);
    }
    return d;
  };
  auto build_i64_map = [](const std::map<int32_t, int64_t>& m) {
    PyRef d(PyDict_New());
    for (const auto& kv : m) {
      PyRef k(PyLong_FromLong(kv.first));
      PyRef v(PyLong_FromLongLong(kv.second));
      PyDict_SetItem(d.ptr, k.ptr, v.ptr);
    }
    return d;
  };

  PyRef storage_dict = build_nested_cfg(cp.storage);
  PyRef hbm_dict = build_nested_cfg(cp.hbm_configs);
  PyRef kv_w_dict = build_i64_map(cp.kv_write_by_rank);
  PyRef kv_r_dict = build_i64_map(cp.kv_init_read_by_rank);
  PyRef term_idx(PyLong_FromUnsignedLong(cp.terminal_idx));

  PyObject* ret = PyTuple_Pack(7, events_list.ptr, bounds_dict.ptr, term_idx.ptr,
                               storage_dict.ptr, hbm_dict.ptr, kv_w_dict.ptr,
                               kv_r_dict.ptr);
  return ret;
}

static PyMethodDef module_methods[] = {
    {"replay", reinterpret_cast<PyCFunction>(reinterpret_cast<void*>(py_replay)),
     METH_VARARGS | METH_KEYWORDS,
     "C++ accelerated DataFlow multi-request offline replay engine."},
    {"prepare_segments", py_prepare_segments, METH_VARARGS,
     "Compile reusable offline serving templates and their resource configuration."},
    {"replay_segments", py_replay_segments, METH_VARARGS,
     "Replay requests using spans of prepared serving templates."},
    {"compile_phase", reinterpret_cast<PyCFunction>(reinterpret_cast<void*>(py_compile_phase)),
     METH_VARARGS | METH_KEYWORDS,
     "C++ accelerated DataFlow phase compiler (dataflow.tsv + network.csv)."},
    {nullptr, nullptr, 0, nullptr},
};

static struct PyModuleDef module_def = {
    PyModuleDef_HEAD_INIT,
    "_dataflow_replay_cpp",
    "C++17 native extension for dataflow_replay.py",
    -1,
    module_methods,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

}  // namespace

PyMODINIT_FUNC PyInit__dataflow_replay_cpp(void) {
  return PyModule_Create(&module_def);
}
