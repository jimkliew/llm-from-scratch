var files = arguments;
var bad = 0;
for (var i = 0; i < files.length; i++) {
  var f = files[i];
  var src = readFile(f);
  try {
    checkModuleSyntax(src);
    print("ok   " + f);
  } catch (e) {
    bad++;
    print("FAIL " + f + "\n     " + e);
  }
}
print(bad === 0 ? "\nAll modules parse." : "\n" + bad + " file(s) failed to parse.");
