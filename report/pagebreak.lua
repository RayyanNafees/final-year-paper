-- Turn a \newpage line into a page break in Word output too.
function RawBlock(el)
  if el.text:match("^\\newpage") and FORMAT:match("docx") then
    return pandoc.RawBlock("openxml", '<w:p><w:r><w:br w:type="page"/></w:r></w:p>')
  end
end
