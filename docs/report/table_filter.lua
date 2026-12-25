-- Report-specific Pandoc Lua filter.
-- 1. Wrap tables in a font-size group so wide tables fit inside the text block.
--    Tables with 8+ columns use \scriptsize; 4-7 columns \footnotesize; otherwise \small.
-- 2. Rewrite inline code as \pcode{...} with break opportunities after common
--    separators, preventing long paths/identifiers from overflowing narrow cells.

local latex_special = {
  ["\\"] = "\\textbackslash{}",
  ["&"] = "\\&",
  ["%"] = "\\%",
  ["$"] = "\\$",
  ["#"] = "\\#",
  ["_"] = "\\_",
  ["{"] = "\\{",
  ["}"] = "\\}",
  ["~"] = "\\textasciitilde{}",
  ["^"] = "\\textasciicircum{}",
  ["<"] = "\\textless{}",
  [">"] = "\\textgreater{}",
}

local break_after = {
  ["/"] = true,
  ["_"] = true,
  ["-"] = true,
  [","] = true,
  ["("] = true,
  [")"] = true,
  [";"] = true,
  [":"] = true,
  ["="] = true,
  ["."] = true,
}

function Code(el)
  local out = {}
  for _, cp in utf8.codes(el.text) do
    local ch = utf8.char(cp)
    if ch == " " then
      out[#out + 1] = " "
    else
      local escaped = latex_special[ch]
      if escaped then
        out[#out + 1] = escaped
      else
        out[#out + 1] = ch
      end
      if break_after[ch] then
        out[#out + 1] = "\\allowbreak{}"
      end
    end
  end
  if out[#out] == "\\allowbreak{}" then
    out[#out] = nil
  end
  return pandoc.RawInline("latex", "\\pcode{" .. table.concat(out) .. "}")
end

local function table_body_rows(tbl)
  local rows = 0
  for _, body in ipairs(tbl.bodies) do
    rows = rows + #body.body
  end
  return rows
end

local function wrap_tables(blocks)
  local out = pandoc.List()
  for _, block in ipairs(blocks) do
    if block.t == "Table" then
      local ncols = #block.colspecs
      local size = "\\small"
      if ncols >= 8 then
        size = "\\scriptsize"
      elseif ncols >= 4 then
        size = "\\footnotesize"
      end
      out:insert(pandoc.RawBlock("latex", "\\begingroup" .. size))
      -- Keep small tables (<= 8 body rows) on a single page; long tables may split.
      if table_body_rows(block) <= 8 then
        out:insert(pandoc.RawBlock("latex", "\\noindent\\begin{minipage}{\\linewidth}"))
        out:insert(block)
        out:insert(pandoc.RawBlock("latex", "\\end{minipage}"))
      else
        out:insert(block)
      end
      out:insert(pandoc.RawBlock("latex", "\\endgroup"))
    elseif block.t == "Div" then
      block.content = wrap_tables(block.content)
      out:insert(block)
    else
      out:insert(block)
    end
  end
  return out
end

function Pandoc(doc)
  doc.blocks = wrap_tables(doc.blocks)
  return doc
end
