import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from sc2shop.galaxy import Program,VM,GalaxyError


class Host:
    def constant(self,name):raise GalaxyError('Unknown '+name)
    def call(self,name,*args):raise GalaxyError('Unexpected native '+name)


class GalaxyTests(unittest.TestCase):
    def vm(self,source):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.galaxy'
            path.write_text(source,encoding='utf-8')
            return VM(Program(path),Host())

    def test_numeric_types_and_reference_mutation(self):
        vm=self.vm('''
        struct S { fixed x; int y; }; S s; fixed[3] a;
        fixed ratio(fixed n) { return 1 / n; }
        void alter(structref<S> item) { item.x=2; item.y=4.8; }
        fixed check() { fixed x=2; alter(s); a[1]=2; return 1/x+1/s.x+1/a[1]+ratio(2); }
        int integer() { return -7 / 3; }
        ''')
        self.assertEqual(vm.call('check'),2.0)
        self.assertEqual(vm.globals['s']['y'],4)
        self.assertEqual(vm.call('integer'),-2)

    def test_control_flow_and_short_circuit(self):
        vm=self.vm('''
        int total(){ int n=0; for(int i=0;i<6;i+=1){if(i==2){continue;} if(i==5){break;} n+=i;} return n; }
        bool guard(){return false && UnimplementedNative();}
        ''')
        self.assertEqual(vm.call('total'),8)
        self.assertFalse(vm.call('guard'))

    def test_bounds_are_strict(self):
        vm=self.vm('int[2] a; int bad(){return a[2];}')
        with self.assertRaisesRegex(GalaxyError,'outside'):vm.call('bad')

    def test_instruction_budget(self):
        vm=self.vm('void spin(){while(true){}}')
        vm.budget=100
        with self.assertRaisesRegex(GalaxyError,'budget'):vm.call('spin')

    def test_map_defined_event_registration_is_not_skipped(self):
        vm=self.vm('''
        int registered;
        void TriggerAddEvent_HeroRefreshCostUpdate(int value) { registered += value; }
        int check() {
            TriggerAddEvent_HeroRefreshCostUpdate(7);
            TriggerAddEventUnitDies(unknownEngineHandle);
            return registered;
        }
        ''')
        self.assertEqual(vm.call('check'),7)

    def test_native_attribute_base_and_bonus_are_separate(self):
        from sc2shop.host import Host as NativeHost
        from sc2shop.transaction import transaction
        host=NativeHost.__new__(NativeHost)
        host.native_calls=Counter();host.rng=random.Random(0)
        unit={'custom':{}}
        host.call('UnitSetAttributePoint',unit,'buff',True,7)
        host.call('UnitSetAttributePoint',unit,'buff',False,2)
        self.assertEqual(host.call('UnitGetAttributePoint',unit,'buff',True),7)
        with transaction(host,rollback=True):host.call('UnitSetAttributePoint',unit,'buff',True,9)
        self.assertEqual(host.call('UnitGetAttributePoint',unit,'buff',True),7)
        self.assertEqual(host.call('UnitGetAttributePoint',unit,'buff',False),2)

    def test_pow2_integer_hero_count(self):
        from sc2shop.host import Host as NativeHost
        host=NativeHost.__new__(NativeHost)
        host.native_calls=Counter()
        self.assertEqual([host.call('Pow2I',i) for i in range(5)],[1,2,4,8,16])
        with self.assertRaises(GalaxyError):host.call('Pow2I',0.5)


if __name__=='__main__':unittest.main()
