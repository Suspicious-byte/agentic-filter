// PDG export for one shard. Every input file holds exactly one function and is
// named {fid}.c, so the CPG filename is the only reliable key back to the
// corpus: joern-export names its output by method index, and method names
// repeat freely across PrimeVul projects.

@main def run(srcDir: String, dotDir: String, nodesDir: String) = {
  importCode.c(inputPath = srcDir, projectName = "shard")
  val dots = better.files.File(dotDir).createDirectories()
  val nodes = better.files.File(nodesDir).createDirectories()

  cpg.method.isExternal(false).whereNot(_.nameExact("<global>")).foreach { m =>
    val stem = better.files.File(m.filename).nameWithoutExtension
    m.dotPdg.headOption.foreach { d => (dots / s"$stem.dot").write(d) }

    // The PDG dot labels a call node with its callee, not its node type, and
    // carries no IDENTIFIER or LITERAL nodes at all, so feat_v1 cannot be built
    // from it. Node ids agree with the dot, which is what joins the two.
    val ns = m.ast.l.map { n =>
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
      ujson.write(ujson.Obj("name" -> m.name, "nodes" -> ujson.Arr.from(ns)))
    )
  }
}
