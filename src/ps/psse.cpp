#include <algorithm>
#include <cctype>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <numeric>
#include <sstream>
#include <variant>

#include <psse.hpp>
#include <psimpl.h>
#include <utils.h>

using namespace std::string_literals;

namespace exago {
namespace psse {

template <typename T> bool Approx(T a, T b, T rtol = 1.0e-5) {
  return std::fabs(a - b) <= rtol * std::max(std::fabs(a), std::fabs(b));
}

[[noreturn]] void Error(const std::string &message) {
  ExaGOLog(EXAGO_LOG_ERROR, message);
  throw ExaGOError(message);
}

void Warn(const std::string &message) { ExaGOLog(EXAGO_LOG_WARN, message); }

std::string RemoveNulls(std::string str) {
  str.erase(std::remove(str.begin(), str.end(), '\0'), str.end());
  return str;
}

std::string RemoveTrailingWhitespace(std::string str) {
  auto notspace = [](char c) { return !std::isspace(c); };
  str.erase(std::find_if(rbegin(str), rend(str), notspace).base(), end(str));
  return str;
}

std::string Strip(std::string str) {
  auto notspace = [](char c) { return !std::isspace(c); };
  str.erase(begin(str), std::find_if(begin(str), end(str), notspace));
  str.erase(std::find_if(rbegin(str), rend(str), notspace).base(), end(str));
  return str;
}

int CountWords(const std::string &str) {
  std::stringstream stream(str);
  std::istream_iterator<std::string> it(stream);
  std::istream_iterator<std::string> end;
  return static_cast<int>(std::distance(it, end));
}

std::string ReadLine(std::istream &is) {
  std::string line;
  std::getline(is, line);
  return Strip(line);
}

std::istream &SkipLeadingWhitespace(std::istream &is) {
  while (std::isspace(is.peek()) && is.peek() != '\n') {
    is.get();
  }
  return is;
}

bool IsQRecord(std::istream &is) {
  bool result = false;
  if (SkipLeadingWhitespace(is).peek() == 'Q') {
    is.get();
    auto eof = std::char_traits<char>::eof();
    if (is.peek() == eof || std::isspace(is.peek())) {
      result = true;
    }
    is.unget();
  }
  return result;
}

struct QuoteStringParse {
  std::string &str;

private:
  friend std::istream &operator>>(std::istream &is, QuoteStringParse &&qs) {
    SkipLeadingWhitespace(is);

    // Check for and remove opening quote
    char qc = is.peek();
    if (!(qc == '\'' || qc == '\"')) {
      Error("First character expected to be single or double quote");
    }
    // Skip opening quote
    is.get();

    // Get line to closing quote
    std::getline(is, qs.str, qc);

    // Check for eof
    if (is.peek() == std::char_traits<char>::eof()) {
      // Put stream in eof state
      is.get();
    }

    qs.str = Strip(qs.str);

    return is;
  }
};

struct NonEmptyStringParse {
  std::string &str;

private:
  friend std::istream &operator>>(std::istream &is, NonEmptyStringParse &&nes) {
    SkipLeadingWhitespace(is);

    // Check for opening quote
    auto qc = is.peek();
    if (qc == '\'' || qc == '\"') {
      is >> QuoteStringParse{nes.str};
    } else {
      is >> nes.str;
    }

    // Check non-empty
    if (nes.str.empty()) {
      Error("Non-empty string required");
    }

    return is;
  }
};

class BusIdentifier {
public:
  bool IsTypeInt() const { return std::holds_alternative<int>(var_); }

  int GetInt() const {
    if (IsTypeInt()) {
      return std::get<int>(var_);
    } else {
      return 0;
    }
  }

  bool IsTypeString() const {
    return std::holds_alternative<std::string>(var_);
  }

  std::string GetString() const {
    if (IsTypeString()) {
      return std::get<std::string>(var_);
    } else {
      return "";
    }
  }

  BusRef ToBusRef() const {
    return BusRef{static_cast<std::size_t>(GetInt()), GetString()};
  }

private:
  friend std::istream &operator>>(std::istream &is, BusIdentifier &p) {
    SkipLeadingWhitespace(is);

    // Check for opening quote
    auto qc = is.peek();
    if (qc == '\'' || qc == '\"') {
      is >> QuoteStringParse{p.var_.emplace<std::string>()};
    } else {
      is >> p.var_.emplace<int>();
    }

    return is;
  }

  std::variant<int, std::string> var_;
};

class LineItemStream;

class CheckedLineItemStream {
public:
  CheckedLineItemStream(LineItemStream &lis) : lis_(lis) {}

  template <typename T> CheckedLineItemStream &operator>>(T &&item);

private:
  LineItemStream &lis_;
};

struct CheckStream {};

inline constexpr CheckStream Check{};

class ReqLineItemStream {
public:
  ReqLineItemStream(LineItemStream &lis) : lis_(lis) {}

  template <typename T> ReqLineItemStream &operator>>(T &&item);

private:
  LineItemStream &lis_;
};

struct ReqStream {};

inline constexpr ReqStream Req{};

class LineItemStream : public std::istream {
  friend class ReqLineItemStream;

public:
  LineItemStream() = delete;
  LineItemStream(std::istream &is) : std::istream(is.rdbuf()), is_(&is) {
    do {
      NextLine();
    } while (!Empty() && StartsWith("@!"));
  }

  CheckedLineItemStream Checked() { return CheckedLineItemStream(*this); }
  ReqLineItemStream Required() { return ReqLineItemStream(*this); }

  operator bool() const { return !q_.empty(); }

  bool Empty() const noexcept { return q_.empty(); }
  std::size_t Size() const noexcept { return q_.size(); }
  const std::string &Raw() const noexcept { return line_; }

  bool StartsWith(const std::string &sub) const {
    if (q_.empty()) {
      return false;
    }
    return q_.front().find(sub) == 0;
  }

  bool IsSectionHeader() {
    if (Empty()) {
      return false;
    }
    if (Size() <= 2) {
      if (Strip(q_.front()).find("0") == 0) {
        auto remainder = Strip(q_.front().substr(1));
        if (remainder.empty() || remainder.find("/") == 0) {
          return true;
        }
      }
    }
    return false;
  }

  LineItemStream &NextLine() {
    q_.clear();
    if (IsQRecord(*is_) || is_->eof()) {
      return *this;
    }
    line_ = ReadLine(*is_);
    if (line_.empty()) {
      return *this;
    }
    if (line_.find("@!") == 0 || line_.find("0 /") == 0) {
      q_.push_back(line_);
      return *this;
    }
    auto noComment = line_.substr(0, line_.find("/ "s));
    std::istringstream iss(noComment);
    for (std::string item; std::getline(iss, item, ',');) {
      item = RemoveNulls(Strip(item));
      CheckForSpanningQuoteString(item, iss);
      CheckSingleItem(item);
      q_.push_back(item);
    }
    return *this;
  }

  std::string String() const { return line_; }

  template <typename T> LineItemStream &operator>>(T &&item) {
    if (!q_.front().empty()) {
      std::istringstream(q_.front()) >> std::forward<T>(item);
    }
    q_.pop_front();
    return *this;
  }

  CheckedLineItemStream operator>>(CheckStream) { return Checked(); }

  ReqLineItemStream operator>>(ReqStream) { return Required(); }

private:
  friend std::string ReadLine(LineItemStream &in) {
    std::string out;
    for (auto &&item : in.q_) {
      out += " " + item;
    }
    return out;
  }

  void CheckForSpanningQuoteString(std::string &item, std::istringstream &iss) {
    char fc = item.front();
    if (fc == '\'' || fc == '\"') {
      if (item.back() != fc) {
        for (std::string tmpItem; std::getline(iss, tmpItem, ',');) {
          tmpItem = RemoveTrailingWhitespace(tmpItem);
          item += ',' + tmpItem;
          if (item.back() == fc) {
            return;
          }
        }
        Error("PSS(R)E parser: Open-ended quote string");
      }
    }
  }

  void CheckSingleItem(const std::string &item) {
    if (item.empty()) {
      return;
    }
    std::istringstream iss(item);
    std::string p;
    if (iss.peek() == '\'' || iss.peek() == '\"') {
      while (iss.peek() == '\'' || iss.peek() == '\"') {
        iss >> QuoteStringParse{p};
      }
    } else {
      iss >> p;
    }
    if (!iss.eof()) {
      Error("PSS(R)E parser: Space delimiters not supported");
    }
  }

  std::istream *is_{nullptr};

  std::string line_;
  std::deque<std::string> q_;
};

template <typename T>
inline CheckedLineItemStream &CheckedLineItemStream::operator>>(T &&item) {
  if (lis_.Size() > 0) {
    lis_ >> std::forward<T>(item);
  }
  return *this;
}

template <typename T>
inline ReqLineItemStream &ReqLineItemStream::operator>>(T &&item) {
  if (lis_.q_.empty() || lis_.q_.front().empty()) {
    Error("No default allowed for this item");
  }
  lis_ >> std::forward<T>(item);
  return *this;
}

CaseID ParseCaseID(std::istream &is) {
  CaseID cid;
  LineItemStream firstLine(is);
  if (firstLine.Size() > 6) {
    Warn("PSS(R)E parser: Missing case identification record (assume v33)");
    is.clear();
    is.seekg(0, std::ios::beg);
    return cid;
  }
  std::string record;
  auto recordLineStream = std::stringstream(firstLine.String());
  std::getline(recordLineStream, record, '/');
  std::istringstream rec_stream(record);
  LineItemStream lis(rec_stream);
  auto clis = lis.Checked();
  clis >> cid.ic >> cid.sbase >> cid.rev;
  int supported[] = {32, 33, 34};
  if (std::find(std::begin(supported), std::end(supported), cid.rev) ==
      std::end(supported)) {
    Error("PSS(R)E parser: Power Flow Raw Data Files are supported only for "
          "versions 32, 33 and 34. This file is tagged version " +
          std::to_string(cid.rev));
  }
  clis >> cid.xfrrat >> cid.nxfrat >> cid.basfrq;

  cid.extra[0] = ReadLine(recordLineStream);
  if (is && !IsQRecord(is) && !is.eof()) {
    cid.extra[1] = ReadLine(is);
    cid.extra[2] = ReadLine(is);
  }
  return cid;
}

void SkipSystemWideData(std::istream &is) {
  LineItemStream lis(is);
  while (!lis.Empty() && !lis.StartsWith("0 /")) {
    lis.NextLine();
  }
}

struct Parser {
  int rev{34};
  bool ref_bus_names{false};

  struct BusCheck {
    Parser &parser;
    BusRef &busref;

  private:
    template <typename TIStream>
    friend TIStream &operator>>(TIStream &is, BusCheck &&busck) {
      BusIdentifier i;
      is >> i;
      if (i.IsTypeString()) {
        busck.parser.ref_bus_names = true;
      }
      busck.busref = i.ToBusRef();
      return is;
    }
  };

  BusCheck BusIdParse(BusRef &br) { return {*this, br}; }

  void Unsupported(const std::string &type) {
    // Error("PSS(R)E parser: Unsupported record type: " + type);
    Warn("PSS(R)E parser: Unsupported record type: " + type);
  }

  void Untested(const std::string &type) {
    Warn("PSS(R)E parser: Record type: " + type + " remains untested.");
  }

#define WARN_UNTESTED(name)                                                    \
  static bool warned = false;                                                  \
  if (!warned) {                                                               \
    Untested(#name);                                                           \
    warned = true;                                                             \
  }

  SystemWideData ParseSystemWideData(std::istream &is) {
    if (rev >= 34) {
      LineItemStream firstLine(is);
      if (firstLine.Size() > 6) {
        Warn("PSS(R)E parser: Missing system-wide data (assume first line is "
             "bus record)");
        is.clear();
        is.seekg(0, std::ios::beg);
        return {};
      }
      Unsupported("SystemWideData");
      SkipSystemWideData(is);
    }
    return {};
  }

#define UNSUPPORTED(name)                                                      \
  void ParseRecord(LineItemStream &, name &) { Unsupported(#name); }

  void ParseRecord(LineItemStream &lis, Bus &bus) {
    lis >> Req >> bus.i;
    auto clis = lis.Checked();
    clis >> QuoteStringParse{bus.name};
    // TODO: do we actually need this?
    // if (bus.name.empty()) {
    //   bus.name = "BUS" + std::to_string(bus.i);
    // }
    clis >> bus.baskv >> bus.ide >> bus.area >> bus.zone >> bus.owner >>
        bus.vm >> bus.va >> bus.nvhi >> bus.nvlo >> bus.evhi >> bus.evlo;
  }

  void ParseRecord(LineItemStream &lis, Load &ld) {
    lis >> Req >> BusIdParse(ld.i);
    auto clis = lis.Checked();
    clis >> QuoteStringParse{ld.id} >> ld.status >> ld.area >> ld.zone >>
        ld.pl >> ld.ql >> ld.ip >> ld.iq >> ld.yp >> ld.yq >> ld.owner >>
        ld.scale >> ld.intrpt;
    if (rev >= 34) {
      clis >> ld.dgenp >> ld.dgenq >> ld.dgenm;
    }
  }

  void ParseRecord(LineItemStream &lis, FixedBusShunt &sh) {
    lis >> Req >> BusIdParse(sh.i);
    auto clis = lis.Checked();
    clis >> QuoteStringParse{sh.id} >> sh.status >> sh.gl >> sh.bl;
  }

  void ParseRecord(LineItemStream &lis, Generator &gen) {
    lis >> Req >> BusIdParse(gen.i);
    auto clis = lis.Checked();
    clis >> QuoteStringParse{gen.id} >> gen.pg >> gen.qg >> gen.qt >> gen.qb >>
        gen.vs >> BusIdParse(gen.ireg) >> gen.mbase >> gen.zr >> gen.zx >>
        gen.rt >> gen.xt >> gen.gtap >> gen.stat >> gen.rmpct >> gen.pt >>
        gen.pb;
    for (std::size_t oi = 0; oi < 4; ++oi) {
      clis >> gen.owners[oi].owner >> gen.owners[oi].fraction;
    }
    clis >> gen.wmod >> gen.wpf;
    if (rev >= 34) {
      clis >> gen.nreg;
    }
  }

  void ParseRecord(LineItemStream &lis, Branch &br) {
    lis >> Req >> BusIdParse(br.i) >> BusIdParse(br.j);
    lis >> Check >> QuoteStringParse{br.ckt};
    lis >> Req >> br.r >> br.x;
    auto clis = lis.Checked();
    clis >> br.b;
    if (rev >= 34) {
      clis >> QuoteStringParse{br.name};
    }
    clis >> br.rates[0] >> br.rates[1] >> br.rates[2];
    if (rev >= 34) {
      for (std::size_t ri = 3; ri < br.rates.size(); ++ri) {
        clis >> br.rates[ri];
      }
    }
    clis >> br.gi >> br.bi >> br.gj >> br.bj >> br.st >> br.met >> br.len;
    for (std::size_t oi = 0; oi < 4; ++oi) {
      clis >> br.owners[oi].owner >> br.owners[oi].fraction;
    }
  }

  UNSUPPORTED(SystemSwitchingDevice)

  Winding ParseTransformerWinding(LineItemStream &lis) {
    Winding w;
    auto clis = lis.Checked();
    clis >> w.windv >> w.nomv >> w.ang >> w.rates[0] >> w.rates[1] >>
        w.rates[2];
    if (rev >= 34) {
      clis >> w.rates[3] >> w.rates[4] >> w.rates[5] >> w.rates[6] >>
          w.rates[7] >> w.rates[8] >> w.rates[9] >> w.rates[10] >> w.rates[11];
    }
    clis >> w.cod >> w.cont >> w.rma >> w.rmi >> w.vma >> w.vmi >> w.ntp >>
        w.tab >> w.cr >> w.cx >> w.cnxa;
    return w;
  }

  void ParseRecord(LineItemStream &lis, Transformer &tr) {
    lis >> Req >> BusIdParse(tr.i) >> BusIdParse(tr.j) >> BusIdParse(tr.k);
    auto clis = lis.Checked();
    clis >> QuoteStringParse{tr.ckt} >> tr.cw >> tr.cz >> tr.cm >> tr.mag1 >>
        tr.mag2 >> tr.nmetr >> QuoteStringParse{tr.name} >> tr.stat;
    for (std::size_t oi = 0; oi < 4; ++oi) {
      clis >> tr.owners[0].owner >> tr.owners[0].fraction;
    }
    if (tr.k == 0) {
      // two-winding (3 more rows)
      lis.NextLine();
      lis >> Check >> tr.imp12.r;
      lis >> Req >> tr.imp12.x;
      lis >> Check >> tr.imp12.sbase;
      tr.windings[0] = ParseTransformerWinding(lis.NextLine());
      lis.NextLine() >> Check >> tr.windings[1].windv >> tr.windings[1].nomv;
    } else {
      // three-winding (4 more rows)
      lis.NextLine();
      lis >> Check >> tr.imp12.r;
      lis >> Req >> tr.imp12.x;
      lis >> Check >> tr.imp12.sbase >> tr.imp23.r >> tr.imp23.x >>
          tr.imp23.sbase >> tr.imp31.r >> tr.imp31.x >> tr.imp31.sbase >>
          Check >> tr.vmstar >> tr.anstar;
      tr.windings[0] = ParseTransformerWinding(lis.NextLine());
      tr.windings[1] = ParseTransformerWinding(lis.NextLine());
      tr.windings[2] = ParseTransformerWinding(lis.NextLine());
    }
  }

  void ParseRecord(LineItemStream &lis, AreaInterchange &area) {
    lis >> Req >> area.i;
    auto clis = lis.Checked();
    clis >> BusIdParse(area.isw) >> area.pdes >> area.ptol >>
        QuoteStringParse{area.arname};
  }

  TwoTerminalDCLine::Code ParseMeteredEndCode(CheckedLineItemStream &clis) {
    std::string meter = "I";
    std::string tmp;
    clis >> tmp;
    auto fc = tmp.front();
    if ((fc == '\'' || fc == '\"') && tmp.back() == fc) {
      meter = tmp.substr(1, tmp.size() - 2);
    }
    if (meter == "I") {
      return TwoTerminalDCLine::Code::I;
    } else if (meter == "R") {
      return TwoTerminalDCLine::Code::R;
    } else {
      Error("PSS(R)E parser: Two-Terminal DC Line metered end code must be "
            "either \'I\' or \'R\', got \'" +
            meter + "\'");
    }
  }

  TwoTerminalDCLine::Converter ParseTTDCLConverter(LineItemStream &lis) {
    TwoTerminalDCLine::Converter c;
    lis >> Req >> BusIdParse(c.ip);
    lis >> Req >> c.nb >> c.anmx >> c.anmn >> c.rc >> c.xc >> c.ebas;
    auto clis = lis.Checked();
    clis >> c.tr >> c.tap >> c.tmx >> c.tmn >> c.stp;
    clis >> BusIdParse(c.ic) >> BusIdParse(c.ifrom) >> BusIdParse(c.ito);
    clis >> c.id >> c.xcap >> c.nd;
    return c;
  }

  void ParseRecord(LineItemStream &lis, TwoTerminalDCLine &dc) {
    lis >> Req >> QuoteStringParse{dc.name};
    lis >> Check >> dc.mdc;
    lis >> Req >> dc.rdc >> dc.setvl >> dc.vschd;
    auto clis = lis.Checked();
    clis >> dc.vcmod >> dc.rcomp >> dc.delti;
    dc.meter = ParseMeteredEndCode(clis);
    clis >> dc.dcvmin >> dc.cccitmx >> dc.cccacc;
    dc.rectifier = ParseTTDCLConverter(lis.NextLine());
    dc.inverter = ParseTTDCLConverter(lis.NextLine());
  }

  VSCDCLine::Converter ParseVSCDCLConverter(LineItemStream &lis) {
    VSCDCLine::Converter c;
    lis >> Req >> BusIdParse(c.ibus) >> c.type;
    lis >> Check >> c.mode;
    lis >> Req >> c.dcset;
    auto clis = lis.Checked();
    clis >> c.acset >> c.aloss >> c.bloss >> c.minloss >> c.smax >> c.imax;
    clis >> c.pwf >> c.maxq >> c.minq;
    clis >> BusIdParse(c.vsreg);
    clis >> c.rmpct >> c.nreg;
    return c;
  }

  void ParseRecord(LineItemStream &lis, VSCDCLine &dc) {
    lis >> Req >> QuoteStringParse{dc.name};
    lis >> Check >> dc.mdc;
    lis >> Req >> dc.rdc;
    auto clis = lis.Checked();
    for (std::size_t oi = 0; oi < 4; ++oi) {
      clis >> dc.owners[oi].owner >> dc.owners[oi].fraction;
    }
    dc.converters[0] = ParseVSCDCLConverter(lis.NextLine());
    dc.converters[1] = ParseVSCDCLConverter(lis.NextLine());
  }

  void ParseRecord(LineItemStream &lis, ImpedanceCorrectionTable &ic) {
    WARN_UNTESTED("ImpedanceCorrectionTable");
    using Correction = ImpedanceCorrectionTable::Correction;
    lis >> Req >> ic.i;
    if (rev >= 34) {
      auto readRow = [&]() {
        double t{}, fr{}, fi{};
        lis >> Check >> t >> fr >> fi;
        ic.table.push_back(Correction{t, std::complex(fr, fi)});
      };
      while (lis.Size() != 6) {
        for (std::size_t li = 0; li < 6; ++li) {
          readRow();
        }
        lis.NextLine();
      }
      readRow();
    } else {
      auto clis = lis.Checked();
      ic.table.assign(11, Correction{});
      for (std::size_t ri = 0; ri < 11; ++ri) {
        clis >> ic.table[ri].t >> ic.table[ri].f;
      }
    }
  }

  MultiTerminalDCLine::Converter ParseMTDCLConverter(LineItemStream &lis) {
    MultiTerminalDCLine::Converter c;
    lis >> Req >> BusIdParse(c.ib);
    lis >> Req >> c.n >> c.angmx >> c.angmn >> c.rc >> c.xc >> c.ebas;
    lis >> Check >> c.tr >> c.tap >> c.tpmx >> c.tpmn >> c.tstp;
    lis >> Req >> c.setvl;
    lis >> Check >> c.dcpf >> c.marg >> c.cnvcod;
    return c;
  }

  MultiTerminalDCLine::DCBus ParseDCBus(LineItemStream &lis) {
    MultiTerminalDCLine::DCBus b;
    lis >> Req >> b.idc;
    lis >> Check >> BusIdParse(b.ib) >> b.area >> b.zone >> b.dcname >>
        b.idc2 >> b.rgrnd >> b.owner;
    return b;
  }

  MultiTerminalDCLine::DCLink ParseDCLink(LineItemStream &lis) {
    MultiTerminalDCLine::DCLink l;
    lis >> Req >> l.idc >> l.jdc;
    lis >> Check >> QuoteStringParse{l.ckt} >> l.met >> l.rdc >> l.ldc;
    return l;
  }

  void ParseRecord(LineItemStream &lis, MultiTerminalDCLine &dc) {
    WARN_UNTESTED("MultiTerminalDCLine");
    lis >> Req >> QuoteStringParse{dc.name} >> dc.nconv >> dc.ndcbs >> dc.ndcln;
    lis >> Check >> dc.mdc;
    lis >> Req >> BusIdParse(dc.vconv);
    lis >> Check >> dc.vcmod >> BusIdParse(dc.vconvn);
    for (std::size_t i = 0; i < dc.nconv; ++i) {
      dc.converters.emplace_back(ParseMTDCLConverter(lis.NextLine()));
    }
    for (std::size_t i = 0; i < dc.ndcbs; ++i) {
      dc.dc_buses.emplace_back(ParseDCBus(lis.NextLine()));
    }
    for (std::size_t i = 0; i < dc.ndcln; ++i) {
      dc.dc_links.emplace_back(ParseDCLink(lis.NextLine()));
    }
  }

  void ParseRecord(LineItemStream &lis, MultiSectionLineGroup &grp) {
    WARN_UNTESTED("MultiSectionLineGroup");
    lis >> Req >> BusIdParse(grp.i) >> BusIdParse(grp.j);
    lis >> Check >> QuoteStringParse{grp.id} >> grp.met;
    if (grp.id.size() != 2 || grp.id[0] != '&') {
      Error("PSS(R)E parser: wrong id format for multi-section line group: " +
            grp.id);
    }
    while (lis) {
      lis >> Req >> BusIdParse(grp.dum.emplace_back());
    }
  }

  void ParseRecord(LineItemStream &lis, Zone &zone) {
    lis >> Req >> zone.i;
    lis >> Check >> QuoteStringParse{zone.zoname};
  }

  void ParseRecord(LineItemStream &lis, InterAreaTransfer &tr) {
    WARN_UNTESTED("InterAreaTransfer");
    lis >> Req >> tr.arfrom >> tr.arto;
    std::string trid{"1"};
    lis >> Check >> QuoteStringParse{trid};
    if (trid.size() != 1 || !std::isalnum(trid[0])) {
      Error("PSS(R)E parser: wrong id format for inter-area transfer: " + trid);
    }
    tr.trid = trid[0];
    lis >> Check >> tr.ptran;
  }

  void ParseRecord(LineItemStream &lis, Owner &owner) {
    lis >> Req >> owner.i;
    lis >> Check >> QuoteStringParse{owner.owname};
  }

  void ParseRecord(LineItemStream &lis, FACTSDevice &fc) {
    WARN_UNTESTED("FACTSDevice");
    lis >> Req >> NonEmptyStringParse{fc.name} >> BusIdParse(fc.i);
    lis >> Check >> BusIdParse(fc.j) >> fc.mode >> fc.pdes >> fc.qdes >>
        fc.vset >> fc.shmx >> fc.trmx >> fc.vtmn >> fc.vtmx >> fc.vsmx >>
        fc.imx >> fc.linx >> fc.rmpct >> fc.owner >> fc.set1 >> fc.set2 >>
        fc.vsref >> BusIdParse(fc.fcreg) >> QuoteStringParse{fc.mname} >>
        fc.nreg;
  }

  void ParseRecord(LineItemStream &lis, SwitchedShunt &sh) {
    lis >> Req >> BusIdParse(sh.i);
    auto clis = lis.Checked();
    clis >> sh.modsw >> sh.adjm >> sh.stat >> sh.vswhi >> sh.vswlo >>
        BusIdParse(sh.swreg) >> sh.rmpct >> QuoteStringParse{sh.rmidnt} >>
        sh.binit;
    for (std::size_t bi = 0; bi < 8; ++bi) {
      clis >> sh.blocks[bi].n >> sh.blocks[bi].b;
    }
    clis >> sh.nreg;
  }

  UNSUPPORTED(GNEDevice)
  UNSUPPORTED(InductionMachine)
  UNSUPPORTED(Substation)

  void ParseRecord(LineItemStream &lis, opf::ChangeCode &ch) {
    WARN_UNTESTED("opf::ChangeCode");

    lis >> Req >> ch.icode;
  }

  void ParseRecord(LineItemStream &lis, opf::BusVoltageConstraint &bvc) {
    WARN_UNTESTED("opf::BusVoltageConstraint");

    int bus_id;
    lis >> Req >> bus_id;
    bvc.bus.id = bus_id;
    lis >> Check >> bvc.vnmax >> bvc.vnmin >> bvc.vemax >> bvc.vemin >>
        bvc.ltyp >> bvc.slpen;
  }

  UNSUPPORTED(opf::AdjustableBusShunt)
  UNSUPPORTED(opf::BusLoad)
  UNSUPPORTED(opf::AdjustableBusLoadTable)
  UNSUPPORTED(opf::GeneratorDispatch)
  UNSUPPORTED(opf::ActivePowerDispatchTable)
  UNSUPPORTED(opf::GenerationReserve)
  UNSUPPORTED(opf::GenerationReactiveCapability)
  UNSUPPORTED(opf::AdjustableBranchReactance)

  void ParseRecord(LineItemStream &lis, opf::PiecewiseLinearCostTable &ct) {
    WARN_UNTESTED("opf::PiecewiseLinearCostTable");

    lis >> Req >> ct.ltbl >> Check >> ct.label >> ct.npairs;
    for (std::size_t i = 0; i < ct.npairs; ++i) {
      opf::CoordinatePair crd;
      lis >> Req >> crd.x >> crd.y;
      ct.coords.push_back(crd);
    }
  }

  void ParseRecord(LineItemStream &lis, opf::PiecewiseQuadraticCostTable &ct) {
    WARN_UNTESTED("opf::PiecewiseQuadraticCostTable");

    lis >> Req >> ct.qtbl >> Check >> ct.label >> ct.cost >> ct.npairs;
    for (std::size_t i = 0; i < ct.npairs; ++i) {
      opf::CoordinatePair crd;
      lis >> Req >> crd.x >> crd.y;
      ct.coords.push_back(crd);
    }
  }

  void ParseRecord(LineItemStream &lis, opf::PolyExpCostCurveTable &ct) {
    WARN_UNTESTED("opf::PolyExpCostCurveTable");

    lis >> Req >> ct.ptbl >> Check >> ct.label >> ct.cost >> ct.costlin >>
        ct.costquad >> ct.costexp >> ct.expn;
  }

  UNSUPPORTED(opf::PeriodReserveConstraint)
  UNSUPPORTED(opf::BranchFlowConstraint)
  UNSUPPORTED(opf::InterfaceFlowConstraint)
  UNSUPPORTED(opf::LinearConstraintDependency)

  template <typename T> std::vector<T> ParseRecords(std::istream &is) {
    std::vector<T> recs;
    while (is && !IsQRecord(is) && !is.eof()) {
      LineItemStream lis(is);
      if (lis.IsSectionHeader()) {
        break;
      }
      auto &rec = recs.emplace_back();
      ParseRecord(lis, rec);
    }
    return recs;
  }
};

BusMapping::BusMapping(std::vector<Bus> &buses, bool require_unique_names)
    : req_unique_names_(require_unique_names), buses_(buses) {
  for (std::size_t i = 0; i < buses_.size(); ++i) {
    auto [_, ins] = id_map_.emplace(buses_[i].i, i);
    if (!ins) {
      Error("PSS(R)E parser: Encountered duplicate bus number: " +
            std::to_string(buses_[i].i));
    }
  }
  if (req_unique_names_) {
    for (std::size_t i = 0; i < buses_.size(); ++i) {
      auto [_, ins] = name_map_.emplace(buses_[i].name, i);
      if (!ins) {
        Error("PSS(R)E parser: Encountered duplicate bus name: " +
              buses_[i].name);
      }
    }
  }
}

bool BusMapping::HasBus(std::size_t bus_number) const {
  return (id_map_.count(bus_number) > 0);
}

bool BusMapping::HasBus(const std::string &bus_name) const {
  return (name_map_.count(bus_name) > 0);
}

std::size_t BusMapping::GetInternalIndex(std::size_t bus_number) const {
  return id_map_.at(bus_number);
}

std::size_t BusMapping::GetInternalIndex(const std::string &bus_name) const {
  return name_map_.at(bus_name);
}

const Bus &BusMapping::GetBus(const std::string &bus_name) const {
  return buses_[GetInternalIndex(bus_name)];
}

const Bus &BusMapping::GetBus(std::size_t bus_number) const {
  return buses_[GetInternalIndex(bus_number)];
}

std::size_t BusMapping::GetBusNumber(const std::string &bus_name) const {
  return GetBus(bus_name).i;
}

const std::string &BusMapping::GetBusName(std::size_t bus_number) const {
  return GetBus(bus_number).name;
}

void BusMapping::Resolve(BusRef &busref, BusMapping::Optional optional) const {
  if (req_unique_names_) {
    if (busref.id == 0 && busref.name.empty()) {
      if (optional) {
        return;
      } else {
        Error("Cannot resolve bus id");
      }
    }
    if (busref.id == 0) {
      if (!HasBus(busref.name)) {
        Error("PSS(R)E parser: Bus \'" + busref.name + "\' does not exist");
      }
      const Bus &bus = GetBus(busref.name);
      busref.id = bus.i;
      busref.bus = &bus;
    }
    if (busref.name.empty()) {
      if (!HasBus(busref.id)) {
        Error("PSS(R)E parser: Bus " + std::to_string(busref.id) +
              " does not exist");
      }
      const Bus &bus = GetBus(busref.id);
      busref.name = bus.name;
      busref.bus = &bus;
    }
  } else {
    if (busref.id == 0) {
      if (optional) {
        return;
      }
      Error("PSS(R)E parser: Bus reference number must be positive, got 0");
    }
    if (!HasBus(busref.id)) {
      Error("PSS(R)E parser: Bus " + std::to_string(busref.id) +
            " does not exist");
    }
    busref.bus = &GetBus(busref.id);
  }
}

void Network::ResolveBusIds() {
  using Optional = BusMapping::Optional;
  for (auto &load : loads) {
    bus_mapping->Resolve(load.i);
  }
  for (auto &shunt : fixed_bus_shunts) {
    bus_mapping->Resolve(shunt.i);
  }
  for (auto &gen : generators) {
    bus_mapping->Resolve(gen.i);
    bus_mapping->Resolve(gen.ireg, Optional{});
  }
  for (auto &br : branches) {
    bus_mapping->Resolve(br.i);
    bus_mapping->Resolve(br.j);
  }
  for (auto &tr : transformers) {
    bus_mapping->Resolve(tr.i);
    bus_mapping->Resolve(tr.j);
    bus_mapping->Resolve(tr.k, Optional{});
  }
  for (auto &ar : area_interchanges) {
    bus_mapping->Resolve(ar.isw, Optional{});
  }
  for (auto &dc : two_terminal_dc_lines) {
    bus_mapping->Resolve(dc.rectifier.ip);
    bus_mapping->Resolve(dc.rectifier.ic, Optional{});
    bus_mapping->Resolve(dc.rectifier.ifrom, Optional{});
    bus_mapping->Resolve(dc.rectifier.ito, Optional{});
    bus_mapping->Resolve(dc.inverter.ip);
    bus_mapping->Resolve(dc.inverter.ic, Optional{});
    bus_mapping->Resolve(dc.inverter.ifrom, Optional{});
    bus_mapping->Resolve(dc.inverter.ito, Optional{});
  }
  for (auto &dc : vsc_dc_lines) {
    bus_mapping->Resolve(dc.converters[0].ibus);
    bus_mapping->Resolve(dc.converters[0].vsreg, Optional{});
    bus_mapping->Resolve(dc.converters[1].ibus);
    bus_mapping->Resolve(dc.converters[1].vsreg, Optional{});
  }
  for (auto &dc : multi_terminal_dc_lines) {
    bus_mapping->Resolve(dc.vconv);
    bus_mapping->Resolve(dc.vconvn, Optional{});
    for (auto &conv : dc.converters) {
      bus_mapping->Resolve(conv.ib);
    }
    for (auto &dcbus : dc.dc_buses) {
      bus_mapping->Resolve(dcbus.ib, Optional{});
    }
  }
  for (auto &grp : multi_section_line_groups) {
    bus_mapping->Resolve(grp.i);
    bus_mapping->Resolve(grp.j);
    for (auto &dum : grp.dum) {
      bus_mapping->Resolve(dum);
    }
  }
  for (auto &fc : facts_devices) {
    bus_mapping->Resolve(fc.i);
    bus_mapping->Resolve(fc.j, Optional{});
    bus_mapping->Resolve(fc.fcreg, Optional{});
  }
  for (auto &sh : switched_shunts) {
    bus_mapping->Resolve(sh.i);
    bus_mapping->Resolve(sh.swreg, Optional{});
  }
}

void Network::ResolveDefaults() {
  for (auto &load : loads) {
    if (load.i) {
      if (IsInvalid(load.area)) {
        load.area = load.i->area;
      }
      if (IsInvalid(load.zone)) {
        load.zone = load.i->zone;
      }
      if (IsInvalid(load.owner)) {
        load.owner = load.i->owner;
      }
    }
  }
  auto resolve_o1 = [](auto &comp) {
    if (comp.owners[0].owner == 0) {
      if (comp.i) {
        comp.owners[0].owner = comp.i->owner;
      }
    }
  };
  for (auto &gen : generators) {
    if (IsInvalid(gen.mbase)) {
      gen.mbase = case_id.sbase;
    }
    resolve_o1(gen);
  }
  for (auto &br : branches) {
    resolve_o1(br);
  }
  for (auto &tr : transformers) {
    resolve_o1(tr);
    for (std::size_t wi = 0; wi < 3; ++wi) {
      auto &w = tr.windings[wi];
      if (IsInvalid(w.windv)) {
        if (tr.cw == 2) {
          auto &busref = wi == 0 ? tr.i : wi == 1 ? tr.j : tr.k;
          if (busref) {
            w.windv = busref->baskv;
          }
        } else {
          w.windv = 1.0;
        }
      }
    }
  }
}

std::ifstream TryOpenFile(const std::string &filename) {
  auto quoted_filename = "\'" + filename + "\'";
  if (!std::filesystem::exists(filename)) {
    Error("PSS(R)E parser: File not found: " + quoted_filename);
  }

  std::ifstream is(filename);
  if (!is) {
    Error("PSS(R)E parser: Failed to open file: " + quoted_filename);
  }

  return is;
}

Network::Network(const std::string &filename) : file_name(filename) {
  auto is = TryOpenFile(file_name);
  case_id = ParseCaseID(is);
  auto parser = Parser{case_id.rev};
  system_wide_data = parser.ParseSystemWideData(is);

  buses = parser.ParseRecords<Bus>(is);
  bus_mapping = std::make_unique<BusMapping>(buses, parser.ref_bus_names);

  loads = parser.ParseRecords<Load>(is);
  fixed_bus_shunts = parser.ParseRecords<FixedBusShunt>(is);
  generators = parser.ParseRecords<Generator>(is);
  branches = parser.ParseRecords<Branch>(is);
  if (case_id.rev >= 34) {
    system_switching_devices = parser.ParseRecords<SystemSwitchingDevice>(is);
  }
  transformers = parser.ParseRecords<Transformer>(is);
  area_interchanges = parser.ParseRecords<AreaInterchange>(is);
  two_terminal_dc_lines = parser.ParseRecords<TwoTerminalDCLine>(is);
  vsc_dc_lines = parser.ParseRecords<VSCDCLine>(is);
  impedance_correction_tables =
      parser.ParseRecords<ImpedanceCorrectionTable>(is);
  multi_terminal_dc_lines = parser.ParseRecords<MultiTerminalDCLine>(is);
  multi_section_line_groups = parser.ParseRecords<MultiSectionLineGroup>(is);
  zones = parser.ParseRecords<Zone>(is);
  inter_area_transfers = parser.ParseRecords<InterAreaTransfer>(is);
  owners = parser.ParseRecords<Owner>(is);
  facts_devices = parser.ParseRecords<FACTSDevice>(is);
  switched_shunts = parser.ParseRecords<SwitchedShunt>(is);
  gne_devices = parser.ParseRecords<GNEDevice>(is);
  induction_machines = parser.ParseRecords<InductionMachine>(is);
  substations = parser.ParseRecords<Substation>(is);

  ResolveBusIds();
  ResolveDefaults();
}

Network ParseNetwork(const std::string &filename) { return Network(filename); }

PetscErrorCode ConvertToPS(PS ps, const Network &nw) {
  PetscErrorCode ierr;
  PetscFunctionBegin;

  ps->NgenON = 0;
  ps->NlineON = 0;
  ps->nlineON = 0;

  strcpy(ps->net_file_name, nw.file_name.c_str());
  ps->MVAbase = nw.case_id.sbase;
  ps->maxbusnum =
      std::max_element(begin(nw.buses), end(nw.buses),
                       [](auto &&b1, auto &&b2) { return b1.i < b2.i; })
          ->i;

  auto deg2rad = [](auto &&deg) { return deg * M_PI / 180.0; };

  // buses
  ps->Nbus = ps->nbus = nw.buses.size();
  ierr = PetscCalloc1(ps->Nbus, &ps->bus);
  CHKERRQ(ierr);
  std::size_t maxbusi = 0;
  for (int i = 0; i < ps->Nbus; ++i) {
    auto &dbus = ps->bus[i];
    const auto &sbus = nw.buses[i];
    dbus.bus_i = sbus.i;
    maxbusi = std::max(maxbusi, sbus.i);
    strcpy(dbus.name, sbus.name.c_str());
    dbus.basekV = sbus.baskv;
    dbus.ide = sbus.ide;
    dbus.area = sbus.area;
    dbus.zone = sbus.zone;
    dbus.owner = sbus.owner;
    dbus.vm = sbus.vm;
    dbus.va = deg2rad(sbus.va);
    dbus.nvhi = sbus.nvhi;
    dbus.nvlo = sbus.nvlo;
    dbus.evhi = sbus.evhi;
    dbus.evlo = sbus.evlo;

    if (dbus.ide == REF_BUS) {
      ps->Nref++;
    }
    dbus.internal_i = i;
    dbus.nload = 0;
    dbus.ngen = 0;
    dbus.ngenON = 0;
    dbus.nshunt = 0;
    dbus.Vmax = 1.1;
    dbus.Vmin = 0.9;
    dbus.gl = 0;
    dbus.bl = 0;
    dbus.qrange = 0.0;
    dbus.qmintot = 0.0;
    dbus.Pgtot = 0.0;
    dbus.MVAbasetot = 0.0;
  }

  ps->maxbusnum = maxbusi;
  ierr = PetscCalloc1(ps->maxbusnum + 1, &ps->busext2intmap);
  CHKERRQ(ierr);
  for (int i = 0; i < ps->maxbusnum + 1; i++) {
    ps->busext2intmap[i] = -1;
  }
  for (const auto &[ext_i, int_i] : nw.bus_mapping->GetIdToIdMap()) {
    ps->busext2intmap[ext_i] = int_i;
  }

  // loads
  ps->Nload = ps->nload = nw.loads.size();
  ierr = PetscCalloc1(ps->Nload, &ps->load);
  CHKERRQ(ierr);
  for (int i = 0; i < ps->Nload; ++i) {
    auto &dload = ps->load[i];
    const auto &sload = nw.loads[i];
    dload.bus_i = sload.i;
    strcpy(dload.id, sload.id.c_str());
    dload.status = sload.status;
    dload.area = sload.area;
    dload.zone = sload.zone;
    dload.pl = sload.pl / ps->MVAbase;
    dload.ql = sload.ql / ps->MVAbase;
    dload.ip = sload.ip / ps->MVAbase;
    dload.iq = sload.iq / ps->MVAbase;
    dload.yp = sload.yp / ps->MVAbase;
    dload.yq = sload.yq / ps->MVAbase;
    dload.owner = sload.owner;
    dload.scale = sload.scale;
    dload.intrpt = sload.intrpt;

    auto bus_ii = nw.bus_mapping->GetInternalIndex(dload.bus_i);
    dload.internal_i = bus_ii;
    auto &bus = ps->bus[bus_ii];
    bus.lidx[bus.nload] = i;
    bus.nload++;
  }

  auto add_shunt_to_bus = [ps](std::size_t bus_ii, const FixedBusShunt &shunt) {
    if (ps->bus[bus_ii].nshunt > 0) {
      Warn("Bus " + std::to_string(shunt.i.id) +
           ": more than one fixed shunt at bus not supported. "
           "Simulation will be attempted modeling all shunts as one.");
      ps->bus[bus_ii].gl += shunt.gl / ps->MVAbase;
      ps->bus[bus_ii].bl += shunt.bl / ps->MVAbase;
      return;
    }
    ps->bus[bus_ii].nshunt++;
    ps->bus[bus_ii].gl = shunt.gl / ps->MVAbase;
    ps->bus[bus_ii].bl = shunt.bl / ps->MVAbase;
  };

  // fixed_bus_shunts
  for (auto &shunt : nw.fixed_bus_shunts) {
    if (shunt.status == 0) {
      continue;
    }
    auto bus_ii = nw.bus_mapping->GetInternalIndex(shunt.i);
    add_shunt_to_bus(bus_ii, shunt);
  }
  if (!nw.switched_shunts.empty()) {
    Warn("File \'" + nw.file_name +
         "\' contains \'SWITCHED SHUNT\' data, "
         "which currently is not accurately represented in the PS data "
         "structure. Simulation will be attempted converting to fixed shunts.");
  }
  for (auto &shunt : nw.switched_shunts) {
    if (shunt.stat == 0) {
      continue;
    }
    auto bus_ii = nw.bus_mapping->GetInternalIndex(shunt.i);
    add_shunt_to_bus(bus_ii,
                     FixedBusShunt{shunt.i, "1", shunt.stat, 0.0, shunt.binit});
  }

  // generators
  ps->Ngen = ps->ngen = nw.generators.size();
  ierr = PetscCalloc1(ps->Ngen, &ps->gen);
  CHKERRQ(ierr);
  for (int i = 0; i < ps->Ngen; ++i) {
    auto &dgen = ps->gen[i];
    auto &sgen = nw.generators[i];
    dgen.bus_i = sgen.i;
    strcpy(dgen.id, sgen.id.c_str());
    dgen.pg = sgen.pg / ps->MVAbase;
    dgen.qg = sgen.qg / ps->MVAbase;
    dgen.qt = sgen.qt / ps->MVAbase;
    dgen.qb = sgen.qb / ps->MVAbase;
    dgen.vs = sgen.vs;
    dgen.ireg = sgen.ireg;
    dgen.mbase = sgen.mbase;
    dgen.zr = sgen.zr;
    dgen.zx = sgen.zx;
    dgen.rt = sgen.rt;
    dgen.xt = sgen.xt;
    dgen.gtap = sgen.gtap;
    dgen.status = sgen.stat;
    dgen.rmpct = sgen.rmpct;
    dgen.pt = sgen.pt / ps->MVAbase;
    dgen.pb = sgen.pb / ps->MVAbase;
    dgen.o1 = sgen.owners[0].owner;
    dgen.f1 = sgen.owners[0].fraction;

    dgen.initial_status = dgen.status;
    auto bus_ii = nw.bus_mapping->GetInternalIndex(dgen.bus_i);
    dgen.internal_i = bus_ii;
    auto &bus = ps->bus[bus_ii];
    bus.gidx[bus.ngen] = i;
    bus.ngen++;
    if (dgen.status == 1) {
      if ((dgen.pb <= dgen.pg) && (dgen.pg <= dgen.pt)) {
        dgen.pgs = dgen.pg;
      } else {
        dgen.pgs = (dgen.pb + dgen.pt) / 2.0;
      }
      bus.qrange += (dgen.qt - dgen.qb);
      bus.qmintot += dgen.qb;
      bus.Pgtot += PetscAbsScalar(dgen.pg);
      bus.MVAbasetot += dgen.mbase;
      if (!Approx(dgen.vs, bus.vm)) {
        std::stringstream ss;
        ss << "Generator at bus " << bus.bus_i << std::fixed
           << ": voltage setpoint (" << dgen.vs << ") different from "
           << "bus voltage magnitude (" << bus.vm << "); "
           << "using generator voltage setpoint";
        // Warn(ss.str());
        bus.vm = dgen.vs;
      }
      bus.ngenON++;
      ps->NgenON++;
    }
  }

  // lines
  int nbranch = nw.branches.size();
  int ntrans = nw.transformers.size();
  // TODO
  // int nttdc = nw.two_terminal_dc_lines.size();
  // ps->Nline = ps->nline = nbranch + ntrans + nttdc;
  ps->Nline = ps->nline = nbranch + ntrans;
  ierr = PetscCalloc1(ps->Nline, &ps->line);
  CHKERRQ(ierr);
  auto configure_line = [&nw](auto &line) {
    line.internal_i = nw.bus_mapping->GetInternalIndex(line.fbus);
    line.internal_j = nw.bus_mapping->GetInternalIndex(line.tbus);
    line.tapratio = 1.0;
    line.phaseshift = 0.0;

    auto R = line.r;
    auto X = line.x;
    auto Bc = line.b;

    auto Zm = R * R + X * X;
    auto G = R / Zm;
    auto B = -X / Zm;

    auto tap = line.tapratio;
    auto shift = line.phaseshift;
    auto tap2 = tap * tap;
    auto tapr = tap * cos(shift);
    auto tapi = tap * sin(shift);

    line.yff[0] = G / tap2;
    line.yff[1] = (B + Bc / 2.0) / tap2;

    line.yft[0] = -(G * tapr - B * tapi) / tap2;
    line.yft[1] = -(B * tapr + G * tapi) / tap2;

    line.ytf[0] = -(G * tapr + B * tapi) / tap2;
    line.ytf[1] = -(B * tapr - G * tapi) / tap2;

    line.ytt[0] = G;
    line.ytt[1] = B + Bc / 2.0;
  };
  for (int i = 0; i < nbranch; ++i) {
    auto &dline = ps->line[i];
    auto &sline = nw.branches[i];

    dline.fbus = sline.i;
    dline.tbus = sline.j;
    strcpy(dline.ckt, sline.ckt.c_str());
    dline.r = sline.r;
    dline.x = sline.x;
    dline.b = sline.b;
    dline.rateA = sline.rates[0];
    dline.rateB = sline.rates[1];
    dline.rateC = sline.rates[2];
    dline.gi = sline.gi;
    dline.bi = sline.bi;
    dline.gj = sline.gj;
    dline.bj = sline.bj;
    dline.status = sline.st;
    dline.met = sline.met;
    dline.length = sline.len;
    dline.o1 = sline.owners[0].owner;
    dline.f1 = sline.owners[0].fraction;

    (dline.rateA == 0.0) && (dline.rateA = PETSC_INFINITY);
    if (dline.status == 1) {
      ps->NlineON++;
    }

    configure_line(dline);

    dline.subst_from = dline.subst_to = nullptr;
  }
  for (int i = 0; i < ntrans; ++i) {
    auto &dline = ps->line[i + nbranch];
    auto &sline = nw.transformers[i];

    dline.fbus = sline.i;
    dline.tbus = sline.j;
    // k skipped
    strcpy(dline.ckt, sline.ckt.c_str());
    // cw, cz, cm, mag1, mag2, nmetr, name skipped
    dline.status = sline.stat;
    dline.o1 = sline.owners[0].owner;
    dline.f1 = sline.owners[0].fraction;

    dline.r = sline.imp12.r;
    dline.x = sline.imp12.x;
    dline.sbase12 = sline.imp12.sbase;

    dline.tapratio = sline.windings[0].windv;
    // nomv1 skipped
    dline.phaseshift = sline.windings[0].ang;
    dline.rateA = sline.windings[0].rates[0];
    dline.rateB = sline.windings[0].rates[1];
    dline.rateC = sline.windings[0].rates[2];
    // the rest are skipped

    configure_line(dline);
  }
  // for (int i = 0; i < nttdc; ++i) {
  // auto &dline = ps->line[i + nbranch + ntrans];
  // auto &sline = nw.two_terminal_dc_lines[i];
  // TODO: set up line as dc line
  // }

  auto unsupported_contents_error = [&nw](const std::string &label) {
    std::stringstream ss;
    ss << "File \'" << nw.file_name << "\' contains \'" << label << "\' data, "
       << "which currently is not represented in the PS data structure";
    Warn(ss.str());
  };

  if (!nw.system_switching_devices.empty()) {
    unsupported_contents_error("SYSTEM SWITCHING DEVICE");
  }
  if (!nw.area_interchanges.empty()) {
    unsupported_contents_error("AREA");
  }
  if (!nw.two_terminal_dc_lines.empty()) {
    unsupported_contents_error("TWO-TERMINAL DC");
  }
  if (!nw.vsc_dc_lines.empty()) {
    unsupported_contents_error("VSC DC LINE");
  }
  if (!nw.impedance_correction_tables.empty()) {
    unsupported_contents_error("IMPEDANCE CORRECTION");
  }
  if (!nw.multi_terminal_dc_lines.empty()) {
    unsupported_contents_error("MULTI-TERMINAL DC");
  }
  if (!nw.multi_section_line_groups.empty()) {
    unsupported_contents_error("MULTI-SECTION LINE");
  }
  if (!nw.zones.empty()) {
    unsupported_contents_error("ZONE");
  }
  if (!nw.inter_area_transfers.empty()) {
    unsupported_contents_error("INTER-AREA TRANSFER");
  }
  if (!nw.owners.empty()) {
    unsupported_contents_error("OWNER");
  }
  if (!nw.facts_devices.empty()) {
    unsupported_contents_error("FACTS DEVICE");
  }
  if (!nw.gne_devices.empty()) {
    unsupported_contents_error("GNE DEVICE");
  }
  if (!nw.induction_machines.empty()) {
    unsupported_contents_error("INDUCTION MACHINE");
  }
  if (!nw.substations.empty()) {
    unsupported_contents_error("SUBSTATION");
  }

  PetscFunctionReturn(0);
}

} // namespace psse
} // namespace exago
