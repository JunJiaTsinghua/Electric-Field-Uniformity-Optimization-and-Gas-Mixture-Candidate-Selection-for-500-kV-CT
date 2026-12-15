import com.comsol.model.*;
import com.comsol.model.util.*;
import java.io.*;
import java.nio.file.*;
import java.util.*;
public class TubeChecks{
 static Model m;
 static Path out=Paths.get("three").toAbsolutePath();
 static void cyl(String id,double x,double z,double r,double height){
  GeomSequence g=m.component("c").geom("g");
  g.create(id,"Cylinder");g.feature(id).set("r",r);g.feature(id).set("h",height);g.feature(id).set("pos",new double[]{x,0,z});
 }
 static int[] box(String name,double a,double b,double yc,double lo,double hi){
  m.component("c").selection().create(name,"Box");
  Selection s=m.component("c").selection(name);
  m.component("c").selection(name).set("entitydim",2);
  m.component("c").selection(name).set("xmin",a-.001);m.component("c").selection(name).set("xmax",b+.001);
  m.component("c").selection(name).set("ymin",-.001);m.component("c").selection(name).set("ymax",yc+.001);
  m.component("c").selection(name).set("zmin",lo-.001);m.component("c").selection(name).set("zmax",hi+.001);m.component("c").selection(name).set("condition","inside");
  int[] ids=s.entities();
  System.out.println(name+Arrays.toString(ids));
  return ids;
 }
 static void local(String name,int[] ids,double h){
  MeshSequence ms=m.component("c").mesh("mesh");
  ms.create(name,"Size");ms.feature(name).selection().geom("g",2);ms.feature(name).selection().set(ids);
  ms.feature(name).set("custom","on");
  ms.feature(name).set("hmax",h);ms.feature(name).set("hmaxactive",true);
  ms.feature(name).set("hmin",h*.20);ms.feature(name).set("hminactive",true);
 }
 static double peak(String name,int[] ids){
  m.result().numerical().create(name,"MaxSurface");
  m.result().numerical(name).selection().set(ids);m.result().numerical(name).set("expr","es.normE");m.result().numerical(name).set("unit","kV/mm");
  return m.result().numerical(name).getReal()[0][0];
 }
 static void test(String id,double r,double gap,double hm,double lm,boolean tube,double step)throws Exception{
  String label=id+(tube?"_lead":"_plain")+"_"+step;
  Path result=out.resolve(label+".csv");
  if(Files.exists(result))return;
  double z=500*hm,lo=z-lm/2,hi=z+lm/2,R=r+gap;
  m=ModelUtil.create("Probe");m.component().create("c",true);
  m.component("c").geom().create("g",3);
  GeomSequence g=m.component("c").geom("g");g.lengthUnit("mm");
  cyl("outer",0,0,R,500);cyl("inner",0,-1,r,502);
  cyl("fouter",0,lo+2,124,lm-4);cyl("finner",0,lo+1,120,lm-2);
  g.create("shell","Difference");g.feature("shell").selection("input").set("fouter");g.feature("shell").selection("input2").set("finner");
  for(int k=0;k<2;k++){
   String tag="end"+k;g.create(tag,"Torus");g.feature(tag).set("rmaj",122);g.feature(tag).set("rmin",2);g.feature(tag).set("pos",new double[]{0,0,k==0?lo+2:hi-2});
  }
  if(tube){
   cyl("pipe",165,-2,10,z+2);
   g.create("tip","Sphere");g.feature("tip").set("r",10);g.feature("tip").set("pos",new double[]{165,0,z});
  }
  g.create("air","Difference");g.feature("air").selection("input").set("outer");
  g.feature("air").selection("input2").set(tube?new String[]{"inner","shell","end0","end1","pipe","tip"}:new String[]{"inner","shell","end0","end1"});
  g.create("half","Block");g.feature("half").set("size",new double[]{600,300,520});g.feature("half").set("pos",new double[]{-300,0,-10});
  g.create("cut","Intersection");g.feature("cut").selection("input").set(new String[]{"half","air"});g.feature("cut").set("intbnd",false);
  g.run();
  int[] hv=box("hh",-r,r,r,0,500);
  int[] fp=box("ff",-124,124,124,lo,hi);
  int[] lead=tube?box("tt",155,175,10,0,z+10):new int[0];
  int[] bottom=box("bot",-R,R,R,0,0),top=box("top",-R,R,R,500,500),sym=box("sym",-R,R,0,0,500);
  int[] all=box("aa",-R,R,R,0,500);
  Set<Integer> outer=new TreeSet<Integer>();
  for(int b:all)outer.add(b);
  for(int[] group:new int[][]{hv,fp,lead,top,bottom,sym})for(int b:group)outer.remove(b);
  System.out.println("outer"+outer);
  if(outer.size()!=2||hv.length!=2||fp.length<6||(tube&&lead.length<2))throw new IllegalStateException("boundary counts");
  for(int b:lead)outer.add(b);
  int[] gr=outer.stream().mapToInt(Integer::intValue).toArray();
  m.component("c").material().create("mat","Common");m.component("c").material("mat").propertyGroup("def").set("relpermittivity","1.0006");
  m.component("c").physics().create("es","Electrostatics","g");
  m.component("c").physics("es").create("v","ElectricPotential",2);
  m.component("c").physics("es").feature("v").selection().set(hv);
  m.component("c").physics("es").feature("v").set("V0","500[kV]*sqrt(2/3)");
  m.component("c").physics("es").create("gnd","Ground",2);
  m.component("c").physics("es").feature("gnd").selection().set(gr);
  m.component("c").physics("es").create("fp1","FloatingPotential",2);
  m.component("c").physics("es").feature("fp1").selection().set(fp);m.component("c").physics("es").feature("fp1").set("Q0","0[C]");
  m.component("c").mesh().create("mesh");
  MeshSequence ms=m.component("c").mesh("mesh");
  ms.feature("size").set("custom","on");ms.feature("size").set("hmax",32);ms.feature("size").set("hmin",.3);ms.feature("size").set("hgrad",1.4);
  local("fp",fp,step);local("hv",hv,10);if(tube)local("lead",lead,step*1.5);
  ms.create("tet","FreeTet");ms.run();
  System.out.println("TETS "+ms.getElem("tet")[0].length);
  m.study().create("std");m.study("std").create("stat","Stationary");m.study("std").run();
  m.result().numerical().create("gas","MaxVolume");m.result().numerical("gas").selection().all();m.result().numerical("gas").set("expr","es.normE");m.result().numerical("gas").set("unit","kV/mm");
  double max=m.result().numerical("gas").getReal()[0][0];
  double h=peak("h",hv),f=peak("f",fp),t=tube?peak("t",lead):0;
  m.result().numerical().create("pot","EvalGlobal");m.result().numerical("pot").set("expr","es.fp1.V0_ode/(1[kV])");double u=m.result().numerical("pot").getReal()[0][0];
  System.out.println(label+" "+max+" "+h+" "+f+" "+t+" "+u);
  m.label(label+".mph");m.save(out.resolve(label+".mph").toString());
  try(PrintWriter w=new PrintWriter(Files.newBufferedWriter(result))){
   w.println("design,tube,step_mm,tetrahedra,gas_kV_mm,hv_kV_mm,floating_kV_mm,tube_kV_mm,Ufloat_kV");
   w.println(id+","+tube+","+step+","+ms.getElem("tet")[0].length+","+max+","+h+","+f+","+t+","+u);
  }
  ModelUtil.remove("Probe");
 }
 public static void main(String[] args)throws Exception{
  Files.createDirectories(out);
  test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,false,2.4);
test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,true,2.4);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,false,2.4);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,true,2.4);
test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,false,1.6);
test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,true,1.6);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,false,1.6);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,true,1.6);
test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,false,1.2);
test("P01",84.58638790279754,155.33223351372982,0.5130266617329317,31.872300424370483,true,1.2);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,false,1.2);
test("F27",85.64723881631333,159.83966649202642,0.5625160906352231,31.89874245165494,true,1.2);
 }
}
