// PDG export for one shard. Every input file holds exactly one function and is
// named {fid}.c, so the CPG filename is the only reliable key back to the
// corpus: joern-export names its output by method index, and method names
// repeat freely across PrimeVul projects.
//
// A file can still yield several METHODs. c2cpg turns some local declarations
// into one-line methods of their own, and a PrimeVul record is occasionally more
// than one function, or a diff splice with one function's body pasted into
// another's. Writing every method under the file's fid let a 5-node fragment
// overwrite the function it came from, so exactly one method is exported per
// file and only once it is shown to be the whole function. Every file with a
// method gets a manifest entry saying which way that went, with the chosen
// method's line span.

@main def run(
    srcDir: String,
    dotDir: String,
    nodesDir: String,
    manifestFile: String,
    definesFile: String
) = {
  // Macro definitions for this shard's project profile, as c2cpg flags: NAME
  // (expands to nothing) or NAME=VALUE. See configs/parser_macros.yaml.
  val defines = ujson.read(better.files.File(definesFile).contentAsString).arr.map(_.str).toList
  importCode.c(
    inputPath = srcDir,
    projectName = "shard",
    args = defines.flatMap(d => List("--define", d))
  )
  val dots = better.files.File(dotDir).createDirectories()
  val nodes = better.files.File(nodesDir).createDirectories()

  def span(m: io.shiftleft.codepropertygraph.generated.nodes.Method) =
    (m.lineNumber.map(_.toInt).getOrElse(-1), m.lineNumberEnd.map(_.toInt).getOrElse(-1))

  val byFile = cpg.method.isExternal(false).whereNot(_.nameExact("<global>")).l.groupBy(_.filename)
  val manifest = byFile.map { case (filename, methods) =>
    val stem = better.files.File(filename).nameWithoutExtension

    val chosen = methods.minBy(m => (span(m)._1, -m.ast.size))
    val (start, end) = span(chosen)
    val others = methods.filterNot(_ == chosen)
    val (inside, outside) = others.partition { m =>
      val (s, e) = span(m); s >= start && e <= end
    }
    // Nested methods that span one line are declarations c2cpg promoted to
    // methods (`path fsFileName(...)`). One spanning several lines is a
    // function defined inside a function: impossible in C, a lambda in C++,
    // otherwise a splice.
    val nestedDefs = inside.filter { m =>
      val (s, e) = span(m); e > s && !m.name.startsWith("<lambda>")
    }
    // Whether the chosen method reaches the end of the function is decided by
    // the runner, which knows where the code ends: a trailing comment or
    // #endif is not code, and this side has no lexer to tell.
    val status = if (outside.nonEmpty || nestedDefs.nonEmpty) "multiple_methods" else "resolved"

    if (status == "resolved") {
      chosen.dotPdg.headOption.foreach { d => (dots / s"$stem.dot").write(d) }
      // The PDG dot labels a call node with its callee, not its node type, and
      // carries no IDENTIFIER or LITERAL nodes at all, so feat_v1 cannot be
      // built from it. Node ids agree with the dot, which is what joins the two.
      val ns = chosen.ast.l.map { n =>
        ujson.Obj(
          "id" -> n.id,
          "label" -> n.label,
          "line" -> n.lineNumber.map(_.toInt).getOrElse(-1),
          "name" -> n.propertyOption[String]("NAME").getOrElse(""),
          "code" -> n.code,
          "parent" -> n._astIn.nextOption.map(_.id).getOrElse(-1L),
          // A CONTROL_STRUCTURE carries no NAME, so the loop flag has no other
          // source than this; argIndex is what separates the base of an index
          // expression from the subscript, which the child order alone does not.
          "ctype" -> n.propertyOption[String]("CONTROL_STRUCTURE_TYPE").getOrElse(""),
          "order" -> n.propertyOption[Int]("ORDER").getOrElse(-1),
          "argIndex" -> n.propertyOption[Int]("ARGUMENT_INDEX").getOrElse(-1)
        )
      }
      (nodes / s"$stem.json").write(
        ujson.write(ujson.Obj("name" -> chosen.name, "candidates" -> methods.size, "nodes" -> ujson.Arr.from(ns)))
      )
    }
    stem -> ujson.Obj(
      "status" -> status,
      "method" -> chosen.name,
      "candidates" -> methods.size,
      "nested" -> ujson.Arr.from(inside.map(m => ujson.Str(m.name))),
      "span" -> ujson.Arr(start, end)
    )
  }
  // Written last: its presence is how the runner knows the script got through
  // the whole shard rather than dying part way.
  better.files.File(manifestFile).write(ujson.write(ujson.Obj.from(manifest)))
}
